//! [`ToolNode`]: executes the tool calls of the last assistant message in parallel.

use std::sync::Arc;

use async_trait::async_trait;
use futures::future::join_all;
use indexmap::IndexMap;
use nexura_core::{ExecutionContext, Message, NexuraError, Role, Tool, ToolCall, ToolContext, ToolResult};
use warpra::{BaseStore, Command, Goto, Node, NodeCtx, NodeError, NodeOutput, SendPacket, StreamMode, ToolEvent};
use serde_json::{json, Map, Value};

use crate::schema;

/// Tag a [`Tool`] returns from `tags()` to end the agent loop right after it ran (`return_direct`).
pub const RETURN_DIRECT_TAG: &str = "return_direct";
/// `__type` of the payload `create_react_agent` (version V2) sends to the tools node per call.
pub const TOOL_CALL_WITH_CONTEXT: &str = "tool_call_with_context";
const COMMAND_KEY: &str = "$command";

tokio::task_local! {
    static INJECTED_STORE: Option<Arc<dyn BaseStore>>;
    static TOOL_CALL_WRITER: Arc<dyn Fn(Value) + Send + Sync>;
}

/// Stream a partial output chunk of the tool call that is currently running on the `tools` stream
/// (`ToolRuntime.emit_output_delta`): a `tool-output-delta` event carrying `delta`.
///
/// Call it from inside a tool body. It is a silent no-op outside a [`ToolNode`] call or when the
/// graph was not run with [`StreamMode::Tools`], so tools can leave the calls in place. Like
/// Python's context variable it is not propagated into tasks the tool spawns itself.
pub fn emit_output_delta(delta: impl serde::Serialize) {
    if let Ok(v) = serde_json::to_value(delta) {
        let _ = TOOL_CALL_WRITER.try_with(|w| w(v));
    }
}

/// The graph store while a [`ToolNode`] is running a tool (the `InjectedStore` equivalent).
/// Returns `None` outside a `ToolNode` or when the graph has no store. Not propagated into tasks the
/// tool spawns itself. The graph state is available as `ToolContext::state` (`InjectedState`).
pub fn injected_store() -> Option<Arc<dyn BaseStore>> {
    INJECTED_STORE.try_with(Clone::clone).ok().flatten()
}

/// Error handler returning message content, or `None` to re-raise.
pub type ErrorHandler = Arc<dyn Fn(&NexuraError) -> Option<String> + Send + Sync>;

/// How [`ToolNode`] reacts to a failing tool.
#[derive(Clone, Default)]
pub enum HandleToolErrors {
    /// Argument validation failures (`ToolValidation`, `MalformedToolCallArguments`,
    /// `Validation`) and `ModelRetry` become error tool messages; every other error fails the node.
    #[default]
    Default,
    /// Every error becomes an error tool message (`handle_tool_errors=True`).
    All,
    /// Every error becomes an error tool message with this fixed content.
    Message(String),
    /// A handler returns the message content for errors it handles, `None` to re-raise.
    Handler(ErrorHandler),
    /// Only errors whose `NexuraError::code()` is listed are handled.
    Codes(Vec<String>),
    /// Re-raise everything (`handle_tool_errors=False`).
    Raise,
}

impl HandleToolErrors {
    fn handle(&self, e: &NexuraError) -> Option<String> {
        if matches!(e, NexuraError::Interrupted(_) | NexuraError::Cancelled) {
            return None;
        }
        let text = || format!("Error: {e}\n Please fix your mistakes.");
        match self {
            HandleToolErrors::Default => matches!(
                e,
                NexuraError::ToolValidation { .. } | NexuraError::MalformedToolCallArguments { .. } | NexuraError::Validation(_) | NexuraError::ModelRetry(_)
            )
            .then(text),
            HandleToolErrors::All => Some(text()),
            HandleToolErrors::Message(m) => Some(m.clone()),
            HandleToolErrors::Handler(f) => f(e),
            HandleToolErrors::Codes(c) => c.iter().any(|c| c == e.code()).then(text),
            HandleToolErrors::Raise => None,
        }
    }
}

/// Encode a [`Command`] as a tool result: the tool's text `content` goes back to the model as the
/// tool message, and the node applies the command (the equivalent of a tool returning
/// `Command(update=..., goto=...)`). `Command::resume` is not supported here.
pub fn command_output(content: impl Into<String>, command: &Command) -> nexura_core::ToolOutput {
    let update = command.update.clone().map(|u| match u {
        warpra::types::Update::Map(m) => Value::Object(m),
        warpra::types::Update::Pairs(p) => Value::Object(p.into_iter().collect()),
        warpra::types::Update::Root(v) => v,
    });
    let goto: Vec<Value> = command
        .goto
        .iter()
        .map(|g| match g {
            Goto::Node(n) => json!(n),
            Goto::Send(s) => json!({"send": {"node": s.node, "arg": s.arg}}),
        })
        .collect();
    let mut out = nexura_core::ToolOutput::text(content);
    out.value = Some(json!({COMMAND_KEY: {"update": update, "goto": goto, "graph": command.graph}}));
    out
}

fn parse_command(v: &Value) -> Result<Command, NodeError> {
    let mut cmd = Command::new();
    if let Some(u) = v.get("update").filter(|u| !u.is_null()) {
        cmd = cmd.update(u.clone());
    }
    for g in v.get("goto").and_then(Value::as_array).into_iter().flatten() {
        match g {
            Value::String(s) => cmd = cmd.goto(s.as_str()),
            Value::Object(o) if o.get("send").is_some() => {
                let s = &o["send"];
                let node = s.get("node").and_then(Value::as_str).ok_or_else(|| NodeError::validation("command goto send needs a node"))?;
                cmd = cmd.goto(SendPacket::new(node, s.get("arg").cloned().unwrap_or(Value::Null)));
            }
            other => return Err(NodeError::validation(format!("invalid goto entry in tool command: {other}"))),
        }
    }
    if let Some(g) = v.get("graph").and_then(Value::as_str) {
        cmd.graph = Some(g.to_string());
    }
    Ok(cmd)
}

/// Parse a tool call JSON (`{"id","name","arguments"|"args"}`).
pub(crate) fn call_from_value(v: &Value) -> Result<ToolCall, NodeError> {
    let name = v.get("name").and_then(Value::as_str).ok_or_else(|| NodeError::validation(format!("tool call without a name: {v}")))?;
    let id = v.get("id").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    let mut args = v.get("arguments").or_else(|| v.get("args")).cloned().unwrap_or_else(|| json!({}));
    if let Value::String(s) = &args {
        args = serde_json::from_str(s).map_err(|e| NodeError::validation(format!("tool call arguments for '{name}' are not valid JSON: {e}")))?;
    }
    Ok(ToolCall::new(id, name, args))
}

/// Tool calls of the last assistant message in `messages` (`No AIMessage found in input` otherwise).
pub(crate) fn last_ai_calls(messages: &[Value]) -> Result<Vec<ToolCall>, NodeError> {
    if messages.is_empty() {
        return Err(NodeError::validation("No message found in input"));
    }
    let ai = messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
        .ok_or_else(|| NodeError::validation("No AIMessage found in input"))?;
    ai.get("tool_calls").and_then(Value::as_array).into_iter().flatten().map(call_from_value).collect()
}

fn tool_message(call: &ToolCall, content: String, is_error: bool) -> Message {
    Message::tool(&ToolResult { tool_call_id: call.id.clone(), name: call.name.clone(), content, is_error })
}

fn msg_value(m: &Message) -> Value {
    serde_json::to_value(m).unwrap_or(Value::Null)
}

/// Result of one tool call.
enum Outcome {
    Message(Message),
    Command { message: Message, command: Command },
}

/// Executes tool calls. Input forms (spec 9.2): a list of messages, a state object with the
/// `messages` key, a list of `{"type":"tool_call",...}` objects, or the V2 payload
/// `{"__type":"tool_call_with_context","tool_call":..,"state":..}`. Calls run concurrently and
/// results keep call order.
///
/// * unknown tools produce `Error: x is not a valid tool, try one of [a, b].` error messages;
/// * arguments are validated against the tool's JSON schema (see [`ToolNode::validate_args`]);
/// * errors follow [`HandleToolErrors`];
/// * tools may return [`command_output`] to update state / route;
/// * tools with `requires_approval()` interrupt for a human decision first (see
///   [`ToolNode::approval`]);
/// * the state is passed as `ToolContext::state` and the store through [`injected_store`].
pub struct ToolNode {
    tools: IndexMap<String, Arc<dyn Tool>>,
    messages_key: String,
    handle_errors: HandleToolErrors,
    validate_args: bool,
    approval: bool,
}

impl ToolNode {
    /// New node over `tools`.
    pub fn new(tools: Vec<Arc<dyn Tool>>) -> Self {
        ToolNode {
            tools: tools.into_iter().map(|t| (t.name(), t)).collect(),
            messages_key: "messages".into(),
            handle_errors: HandleToolErrors::Default,
            validate_args: true,
            approval: true,
        }
    }
    /// State key holding the messages (default `messages`).
    pub fn messages_key(mut self, key: impl Into<String>) -> Self {
        self.messages_key = key.into();
        self
    }
    /// Error handling mode.
    pub fn handle_errors(mut self, h: HandleToolErrors) -> Self {
        self.handle_errors = h;
        self
    }
    /// Validate call arguments against `ToolSpec::parameters` before calling (default true);
    /// failures are `ToolValidation` errors.
    pub fn validate_args(mut self, v: bool) -> Self {
        self.validate_args = v;
        self
    }
    /// Interrupt for a human decision before running tools with `requires_approval()` (default
    /// true). The interrupt payload is `{"type":"tool_approval","tool_call":{..}}`; resume with
    /// `true`, `{"approved": true}` or `{"type":"accept"}` to approve, anything else rejects.
    pub fn approval(mut self, v: bool) -> Self {
        self.approval = v;
        self
    }
    /// Names of the registered tools.
    pub fn tool_names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    fn parse_input(&self, input: &Value) -> Result<(Vec<ToolCall>, Value, bool), NodeError> {
        match input {
            Value::Object(o) if o.get("__type").and_then(Value::as_str) == Some(TOOL_CALL_WITH_CONTEXT) => {
                let call = call_from_value(o.get("tool_call").ok_or_else(|| NodeError::validation("tool_call_with_context without tool_call"))?)?;
                Ok((vec![call], o.get("state").cloned().unwrap_or_else(|| json!({})), false))
            }
            Value::Array(a) if a.last().and_then(|l| l.get("type")).and_then(Value::as_str) == Some("tool_call") => {
                Ok((a.iter().map(call_from_value).collect::<Result<_, _>>()?, json!({}), true))
            }
            Value::Array(a) => Ok((last_ai_calls(a)?, json!({ self.messages_key.clone(): a }), true)),
            Value::Object(o) => match o.get(&self.messages_key).and_then(Value::as_array) {
                Some(a) => Ok((last_ai_calls(a)?, input.clone(), false)),
                None => Err(NodeError::validation("No message found in input")),
            },
            _ => Err(NodeError::validation("No message found in input")),
        }
    }

    async fn run_call(&self, call: &ToolCall, state: &Value, exec: &ExecutionContext, decision: Decision, node_ctx: Option<&NodeCtx>) -> Result<Outcome, NodeError> {
        if let Decision::Rejected(reason) = decision {
            return Ok(Outcome::Message(tool_message(call, format!("Tool call '{}' was rejected by the user. {reason}", call.name).trim().to_string(), true)));
        }
        let Some(tool) = self.tools.get(&call.name) else {
            let available = self.tools.keys().cloned().collect::<Vec<_>>().join(", ");
            return Ok(Outcome::Message(tool_message(call, format!("Error: {} is not a valid tool, try one of [{available}].", call.name), true)));
        };
        // `tools` stream mode: tool-started / tool-output-delta / tool-finished / tool-error. Only calls
        // of known tools emit (an unknown tool never runs). Argument validation happens inside the
        // run in Python, so a validation failure is a started + error pair there as well.
        let events = node_ctx.filter(|c| c.wants_stream(StreamMode::Tools));
        if let Some(c) = events {
            c.stream_tool_event(ToolEvent::started(&call.id, &call.name, Some(call.arguments.clone())));
        }
        let errs = if self.validate_args { schema::validate(&tool.spec().parameters, &call.arguments) } else { Vec::new() };
        let result = if errs.is_empty() {
            let ctx = ToolContext { exec: exec.clone(), tool_call_id: Some(call.id.clone()), state: Some(state.clone()), approval_granted: matches!(decision, Decision::Approved) };
            match events {
                Some(c) => {
                    let (c, id) = (c.clone(), call.id.clone());
                    let writer: Arc<dyn Fn(Value) + Send + Sync> = Arc::new(move |delta| c.stream_tool_event(ToolEvent::output_delta(&id, delta)));
                    TOOL_CALL_WRITER.scope(writer, tool.call(call.arguments.clone(), &ctx)).await
                }
                None => tool.call(call.arguments.clone(), &ctx).await,
            }
        } else {
            Err(NexuraError::ToolValidation { tool: call.name.clone(), message: errs.join("; ") })
        };
        if let Some(c) = events {
            match &result {
                // a tool paused by an interrupt (or cancelled) is not failed: it runs again on resume
                Err(NexuraError::Interrupted(_) | NexuraError::Cancelled) => {}
                Err(e) => c.stream_tool_event(ToolEvent::error(&call.id, &e.to_string())),
                Ok(out) => c.stream_tool_event(ToolEvent::finished(&call.id, msg_value(&tool_message(call, out.content.clone(), out.is_error)))),
            }
        }
        match result {
            Ok(out) => {
                let message = tool_message(call, out.content.clone(), out.is_error);
                match out.value.as_ref().and_then(|v| v.get(COMMAND_KEY)) {
                    Some(c) => Ok(Outcome::Command { message, command: parse_command(c)? }),
                    None => Ok(Outcome::Message(message)),
                }
            }
            Err(e) => match self.handle_errors.handle(&e) {
                Some(content) => Ok(Outcome::Message(tool_message(call, content, true))),
                None => Err(NodeError::from(e)),
            },
        }
    }

    /// Run `calls` concurrently against `state` and assemble the node output.
    #[allow(clippy::too_many_arguments)]
    async fn execute(
        &self,
        calls: Vec<ToolCall>,
        state: &Value,
        list_input: bool,
        exec: &ExecutionContext,
        store: Option<Arc<dyn BaseStore>>,
        decisions: Vec<Decision>,
        node_ctx: Option<&NodeCtx>,
    ) -> Result<NodeOutput, NodeError> {
        let futs = calls.iter().zip(decisions).map(|(c, d)| self.run_call(c, state, exec, d, node_ctx));
        let outcomes: Vec<Result<Outcome, NodeError>> = INJECTED_STORE.scope(store, join_all(futs)).await;
        let mut plain: Vec<Value> = Vec::new();
        let mut commands: Vec<Command> = Vec::new();
        let mut parent: Vec<Command> = Vec::new();
        for o in outcomes {
            match o? {
                Outcome::Message(m) => plain.push(msg_value(&m)),
                Outcome::Command { message, mut command } => {
                    if command.graph.as_deref() == Some(Command::PARENT) {
                        parent.push(command);
                        continue;
                    }
                    let tm = msg_value(&message);
                    let mut upd = match command.update.take() {
                        Some(warpra::types::Update::Map(m)) => m,
                        Some(warpra::types::Update::Pairs(p)) => p.into_iter().collect(),
                        Some(warpra::types::Update::Root(v)) => {
                            return Err(NodeError::validation(format!("tool command with a root update is not supported by ToolNode: {v}")));
                        }
                        None => Map::new(),
                    };
                    let msgs = upd.entry(self.messages_key.clone()).or_insert_with(|| json!([]));
                    if let Value::Array(a) = msgs {
                        let has = a.iter().any(|m| m.get("tool_call_id") == tm.get("tool_call_id"));
                        if !has {
                            a.push(tm);
                        }
                    }
                    command.update = Some(warpra::types::Update::Map(upd));
                    commands.push(command);
                }
            }
        }
        if let Some(merged) = merge_parent(parent) {
            commands.push(merged);
        }
        if commands.is_empty() {
            return Ok(NodeOutput::Update(if list_input { Value::Array(plain) } else { json!({ self.messages_key.clone(): plain }) }));
        }
        let mut out = Vec::new();
        if !plain.is_empty() {
            out.push(NodeOutput::Update(json!({ self.messages_key.clone(): plain })));
        }
        out.extend(commands.into_iter().map(NodeOutput::Command));
        Ok(NodeOutput::List(out))
    }

    /// Run the tool calls of the last assistant message in `messages` without a graph (handy for
    /// tests and custom loops). Returns the tool messages in call order; commands and approvals
    /// are not applied.
    pub async fn invoke_messages(&self, messages: &[Message], exec: &ExecutionContext) -> Result<Vec<Message>, NodeError> {
        let calls: Vec<ToolCall> = messages.iter().rev().find(|m| m.role == Role::Assistant).map(|m| m.tool_calls.clone()).unwrap_or_default();
        let state = json!({ self.messages_key.clone(): messages });
        let n = calls.len();
        let out = self.execute(calls, &state, true, exec, None, vec![Decision::NotRequired; n], None).await?;
        let NodeOutput::Update(Value::Array(msgs)) = out else {
            return Err(NodeError::validation("tool returned a command; use the node inside a graph"));
        };
        msgs.into_iter().map(|m| serde_json::from_value(m).map_err(NodeError::from)).collect()
    }
}

fn merge_parent(cmds: Vec<Command>) -> Option<Command> {
    if cmds.is_empty() {
        return None;
    }
    let mut merged = Command::new().parent();
    let mut upd: Map<String, Value> = Map::new();
    for c in cmds {
        merged.goto.extend(c.goto);
        match c.update {
            Some(warpra::types::Update::Map(m)) => merge_update(&mut upd, m),
            Some(warpra::types::Update::Pairs(p)) => merge_update(&mut upd, p.into_iter().collect()),
            _ => {}
        }
    }
    if !upd.is_empty() {
        merged = merged.update(Value::Object(upd));
    }
    Some(merged)
}

fn merge_update(into: &mut Map<String, Value>, from: Map<String, Value>) {
    for (k, v) in from {
        match (into.get_mut(&k), v) {
            (Some(Value::Array(a)), Value::Array(b)) if k == "messages" => a.extend(b),
            (_, v) => {
                into.insert(k, v);
            }
        }
    }
}

#[derive(Clone)]
enum Decision {
    NotRequired,
    Approved,
    Rejected(String),
}

fn decision_from(v: &Value) -> Decision {
    let approved = match v {
        Value::Bool(b) => *b,
        Value::Object(o) => o.get("approved").and_then(Value::as_bool).unwrap_or_else(|| matches!(o.get("type").and_then(Value::as_str), Some("accept" | "approve"))),
        Value::String(s) => matches!(s.as_str(), "accept" | "approve" | "approved" | "yes"),
        _ => false,
    };
    if approved {
        Decision::Approved
    } else {
        Decision::Rejected(v.get("reason").and_then(Value::as_str).unwrap_or("").to_string())
    }
}

#[async_trait]
impl Node for ToolNode {
    async fn call(&self, input: Value, ctx: NodeCtx) -> Result<NodeOutput, NodeError> {
        let (calls, state, list_input) = self.parse_input(&input)?;
        let mut decisions = Vec::with_capacity(calls.len());
        for c in &calls {
            let needs = self.approval && self.tools.get(&c.name).is_some_and(|t| t.requires_approval());
            if needs {
                let answer = ctx.interrupt(json!({"type": "tool_approval", "tool_call": {"id": c.id, "name": c.name, "arguments": c.arguments}}))?;
                decisions.push(decision_from(&answer));
            } else {
                decisions.push(Decision::NotRequired);
            }
        }
        let mut exec = ExecutionContext::new();
        exec.run_id = ctx.config().run_id.clone();
        exec.node_id = Some(ctx.node_name().to_string());
        self.execute(calls, &state, list_input, &exec, ctx.store(), decisions, Some(&ctx)).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_commands_are_merged_into_one() {
        let a = Command::new().parent().goto(SendPacket::new("x", json!(1))).update(json!({"messages": [1], "k": "a"}));
        let b = Command::new().parent().goto(SendPacket::new("y", json!(2))).update(json!({"messages": [2], "k": "b"}));
        let m = merge_parent(vec![a, b]).unwrap();
        assert_eq!(m.graph.as_deref(), Some(Command::PARENT));
        assert_eq!(m.goto.len(), 2);
        match m.update.unwrap() {
            warpra::types::Update::Map(u) => {
                assert_eq!(u["messages"], json!([1, 2]));
                assert_eq!(u["k"], "b");
            }
            other => panic!("{other:?}"),
        }
        assert!(merge_parent(vec![]).is_none());
    }

    #[test]
    fn command_output_roundtrips() {
        let c = Command::new().update(json!({"a": 1})).goto("next").goto(SendPacket::new("w", json!({"z": 1})));
        let out = command_output("text", &c);
        assert_eq!(out.content, "text");
        let back = parse_command(&out.value.unwrap()[COMMAND_KEY]).unwrap();
        assert_eq!(back, c);
    }

    #[test]
    fn error_modes() {
        let v = NexuraError::ToolValidation { tool: "t".into(), message: "bad".into() };
        let x = NexuraError::ToolExecution { tool: "t".into(), message: "boom".into() };
        assert!(HandleToolErrors::Default.handle(&v).is_some());
        assert!(HandleToolErrors::Default.handle(&x).is_none());
        assert!(HandleToolErrors::All.handle(&x).unwrap().contains("Please fix your mistakes"));
        assert_eq!(HandleToolErrors::Message("fixed".into()).handle(&x).unwrap(), "fixed");
        assert!(HandleToolErrors::Raise.handle(&v).is_none());
        assert!(HandleToolErrors::Codes(vec!["TOOL_EXECUTION_ERROR".into()]).handle(&x).is_some());
        assert!(HandleToolErrors::Codes(vec!["TOOL_EXECUTION_ERROR".into()]).handle(&v).is_none());
        assert!(HandleToolErrors::Handler(Arc::new(|e| matches!(e, NexuraError::ToolExecution { .. }).then(|| "h".to_string()))).handle(&x).is_some());
        assert!(HandleToolErrors::All.handle(&NexuraError::Cancelled).is_none(), "cancellation always propagates");
    }

    #[tokio::test]
    async fn invoke_messages_and_input_forms() {
        use nexura_core::{FnTool, ToolOutput, ToolSpec};
        let t: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("echo", "e", json!({"type": "object"})), |a, _| async move { Ok(ToolOutput::json(a)) }));
        let node = ToolNode::new(vec![t]);
        let ai = Message::assistant_tool_calls(None, vec![ToolCall::new("1", "echo", json!({"x": 1})), ToolCall::new("2", "echo", json!("s".to_string()))]);
        let out = node.invoke_messages(&[Message::user("hi"), ai], &ExecutionContext::new()).await.unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].content.as_deref(), Some(r#"{"x":1}"#));
        assert_eq!(out[0].tool_call_id.as_deref(), Some("1"));
        assert!(node.invoke_messages(&[Message::user("hi")], &ExecutionContext::new()).await.unwrap().is_empty());
        // parse_input forms
        let (c, _, list) = node.parse_input(&json!([{"type": "tool_call", "id": "a", "name": "echo", "args": {"k": 1}}])).unwrap();
        assert!(list);
        assert_eq!(c[0].arguments, json!({"k": 1}));
        let (c, st, list) = node.parse_input(&json!({"__type": "tool_call_with_context", "tool_call": {"id": "b", "name": "echo", "arguments": {}}, "state": {"s": 1}})).unwrap();
        assert!(!list);
        assert_eq!((c[0].id.as_str(), st["s"].clone()), ("b", json!(1)));
        assert!(node.parse_input(&json!({"nomessages": 1})).is_err());
        assert!(node.parse_input(&json!({"messages": [{"role": "user", "content": "x"}]})).unwrap_err().to_string().contains("No AIMessage found"));
        assert_eq!(node.tool_names(), ["echo"]);
    }
}
