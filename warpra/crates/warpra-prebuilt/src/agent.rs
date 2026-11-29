//! `create_react_agent`: the prebuilt tool-calling agent graph.

use std::collections::HashSet;
use std::future::Future;
use std::sync::Arc;

use futures::future::BoxFuture;
use futures::StreamExt;
use nexura_core::{collect_stream, ChatModel, ExecutionContext, GenerationRequest, Message, NexuraError, Role, StreamDelta, Tool, ToolCall};
use warpra::{
    BaseStore, CheckpointSaver, CompileOpts, GraphError, NodeCtx, NodeError, Pregel, SendPacket, StateGraph, END, START,
};
use warpra::types::Route;
use warpra::StreamMode;
use serde_json::{json, Value};

use crate::schema;
use crate::tool_node::{HandleToolErrors, ToolNode, RETURN_DIRECT_TAG, TOOL_CALL_WITH_CONTEXT};

const AGENT: &str = "agent";
const TOOLS: &str = "tools";
const PRE: &str = "pre_model_hook";
const POST: &str = "post_model_hook";
const STRUCTURED: &str = "generate_structured_response";
const LLM_INPUT: &str = "llm_input_messages";
const SORRY: &str = "Sorry, need more steps to process this request.";

/// How tool calls are dispatched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AgentVersion {
    /// One `tools` task executes all calls of the AI message.
    V1,
    /// One `tools` task per call (a `Send` each), enabling per-call parallelism and interrupts.
    #[default]
    V2,
}

/// Function building the model input from the state.
pub type PromptFn = Arc<dyn Fn(&Value, &NodeCtx) -> Vec<Message> + Send + Sync>;

/// System prompt configuration.
#[derive(Clone)]
pub enum Prompt {
    /// A system message prepended to the history.
    System(String),
    /// A custom message prepended to the history.
    Message(Message),
    /// Builds the whole model input from the state (the function must include the history).
    Func(PromptFn),
}

/// Final structured-output step: the model is asked for JSON matching `schema`.
#[derive(Clone)]
pub struct ResponseFormat {
    /// Schema name sent to the provider.
    pub name: String,
    /// JSON schema of the response.
    pub schema: Value,
    /// Optional system prompt prepended for this step.
    pub system_prompt: Option<String>,
}

impl ResponseFormat {
    /// Response format with a name and schema.
    pub fn new(name: impl Into<String>, schema: Value) -> Self {
        ResponseFormat { name: name.into(), schema, system_prompt: None }
    }
    /// Add a system prompt for the structured step.
    pub fn with_system_prompt(mut self, p: impl Into<String>) -> Self {
        self.system_prompt = Some(p.into());
        self
    }
}

/// A pre/post model hook: receives the state, returns a state update (a JSON object).
/// A pre-model hook may return `llm_input_messages` to change what the model sees without
/// touching the stored history. Hooks may call `ctx.interrupt(..)`.
pub type Hook = Arc<dyn Fn(Value, NodeCtx) -> BoxFuture<'static, Result<Value, NodeError>> + Send + Sync>;

/// Wrap an async closure as a [`Hook`].
pub fn hook<F, Fut>(f: F) -> Hook
where
    F: Fn(Value, NodeCtx) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Value, NodeError>> + Send + 'static,
{
    Arc::new(move |s, c| Box::pin(f(s, c)))
}

/// Options of [`create_react_agent`].
#[derive(Clone, Default)]
pub struct AgentOptions {
    /// System prompt.
    pub prompt: Option<Prompt>,
    /// Structured output step run when the model stops calling tools.
    pub response_format: Option<ResponseFormat>,
    /// Runs before every model call.
    pub pre_model_hook: Option<Hook>,
    /// Runs after every model call (before tools are dispatched).
    pub post_model_hook: Option<Hook>,
    /// Checkpointer.
    pub checkpointer: Option<Arc<dyn CheckpointSaver>>,
    /// Long-term store (reachable from hooks via `NodeCtx::store` and from tools via `injected_store`).
    pub store: Option<Arc<dyn BaseStore>>,
    /// Static breakpoints before these nodes (`"tools"` for human review of tool calls).
    pub interrupt_before: Vec<String>,
    /// Static breakpoints after these nodes.
    pub interrupt_after: Vec<String>,
    /// Tool dispatch version (default V2).
    pub version: AgentVersion,
    /// Name set on assistant messages and the graph.
    pub name: Option<String>,
    /// Tool error handling of the tools node.
    pub handle_tool_errors: HandleToolErrors,
}

impl AgentOptions {
    /// Default options.
    pub fn new() -> Self {
        Self::default()
    }
    /// Set a system prompt string.
    pub fn prompt(mut self, p: impl Into<String>) -> Self {
        self.prompt = Some(Prompt::System(p.into()));
        self
    }
    /// Set the prompt.
    pub fn with_prompt(mut self, p: Prompt) -> Self {
        self.prompt = Some(p);
        self
    }
    /// Add a structured response step.
    pub fn response_format(mut self, r: ResponseFormat) -> Self {
        self.response_format = Some(r);
        self
    }
    /// Set the pre-model hook.
    pub fn pre_model_hook(mut self, h: Hook) -> Self {
        self.pre_model_hook = Some(h);
        self
    }
    /// Set the post-model hook.
    pub fn post_model_hook(mut self, h: Hook) -> Self {
        self.post_model_hook = Some(h);
        self
    }
    /// Set the checkpointer.
    pub fn checkpointer(mut self, c: Arc<dyn CheckpointSaver>) -> Self {
        self.checkpointer = Some(c);
        self
    }
    /// Set the store.
    pub fn store(mut self, s: Arc<dyn BaseStore>) -> Self {
        self.store = Some(s);
        self
    }
    /// Pause before the tools node so a human can review the pending tool calls.
    pub fn interrupt_before_tools(mut self) -> Self {
        self.interrupt_before.push(TOOLS.into());
        self
    }
    /// Pause before the given nodes.
    pub fn interrupt_before<I: IntoIterator<Item = S>, S: Into<String>>(mut self, nodes: I) -> Self {
        self.interrupt_before.extend(nodes.into_iter().map(Into::into));
        self
    }
    /// Pause after the given nodes.
    pub fn interrupt_after<I: IntoIterator<Item = S>, S: Into<String>>(mut self, nodes: I) -> Self {
        self.interrupt_after.extend(nodes.into_iter().map(Into::into));
        self
    }
    /// Choose the dispatch version.
    pub fn version(mut self, v: AgentVersion) -> Self {
        self.version = v;
        self
    }
    /// Name the agent.
    pub fn name(mut self, n: impl Into<String>) -> Self {
        self.name = Some(n.into());
        self
    }
    /// Set tool error handling.
    pub fn handle_tool_errors(mut self, h: HandleToolErrors) -> Self {
        self.handle_tool_errors = h;
        self
    }
}

fn parse_messages(v: Option<&Value>) -> Result<Vec<Message>, NodeError> {
    let Some(Value::Array(a)) = v else { return Ok(Vec::new()) };
    a.iter()
        .filter(|m| m.get("role").and_then(Value::as_str) != Some("remove"))
        .map(|m| serde_json::from_value::<Message>(m.clone()).map_err(|e| NodeError::validation(format!("invalid message in state: {e}"))))
        .collect()
}

fn last_message(state: &Value) -> Option<&Value> {
    state.get("messages").and_then(Value::as_array).and_then(|a| a.last())
}

/// Stream the model answer as `messages` chunks and fold the deltas into the complete response
/// (`collect_stream`, tool calls assembled by `ToolCallAssembler`). Returns the response and the id
/// shared by the chunks, or `None` when the model cannot stream (the caller falls back to `generate`).
async fn stream_response(
    model: &Arc<dyn ChatModel>,
    req: GenerationRequest,
    ectx: &ExecutionContext,
    ctx: &NodeCtx,
    name: &Option<String>,
) -> Result<Option<(nexura_core::ModelResponse, String)>, NodeError> {
    let deltas = match model.stream(req, ectx).await {
        Ok(d) => d,
        Err(NexuraError::Capability { .. }) => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let id = uuid::Uuid::new_v4().to_string();
    let (chunk_ctx, chunk_id, chunk_name) = (ctx.clone(), id.clone(), name.clone());
    let tee = deltas.inspect(move |d| {
        if let Ok(d) = d {
            if let Some(chunk) = delta_chunk(d, &chunk_id, &chunk_name) {
                chunk_ctx.stream_message(chunk);
            }
        }
    });
    let mut resp = collect_stream(Box::pin(tee)).await.map_err(NodeError::from)?;
    // the assembler keeps the raw argument text; the non-streaming path has none, so drop it to keep both messages equal
    for c in &mut resp.message.tool_calls {
        c.raw_arguments = None;
    }
    Ok(Some((resp, id)))
}

/// The `messages` chunk of one streamed delta (`None` for deltas that carry no visible content).
fn delta_chunk(d: &StreamDelta, id: &str, name: &Option<String>) -> Option<Value> {
    let mut chunk = json!({"role": "assistant", "chunk": true, "id": id});
    match d {
        StreamDelta::TextDelta { text } if !text.is_empty() => chunk["content"] = json!(text),
        StreamDelta::ToolCallDelta { index, id: call_id, name: tool, arguments_delta } => {
            chunk["tool_calls"] = json!([{"index": index, "id": call_id, "name": tool, "arguments": arguments_delta.clone().unwrap_or_default()}]);
        }
        _ => return None,
    }
    if let Some(n) = name {
        chunk["name"] = json!(n);
    }
    Some(chunk)
}

fn call_json(c: &Value) -> Value {
    json!({"id": c.get("id"), "name": c.get("name"), "arguments": c.get("arguments").or_else(|| c.get("args")).cloned().unwrap_or_else(|| json!({}))})
}

fn calls_of(m: &Value) -> Vec<Value> {
    m.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default()
}

fn is_ai(m: &Value) -> bool {
    m.get("role").and_then(Value::as_str) == Some("assistant")
}

fn validate_chat_history(messages: &[Message]) -> Result<(), NodeError> {
    let answered: HashSet<&str> = messages.iter().filter(|m| m.role == Role::Tool).filter_map(|m| m.tool_call_id.as_deref()).collect();
    let missing: Vec<&ToolCall> = messages.iter().filter(|m| m.role == Role::Assistant).flat_map(|m| m.tool_calls.iter()).filter(|c| !answered.contains(c.id.as_str())).collect();
    if missing.is_empty() {
        return Ok(());
    }
    let shown: Vec<String> = missing.iter().take(3).map(|c| format!("{} ({})", c.name, c.id)).collect();
    Err(NodeError::validation(format!(
        "Found AIMessages with tool_calls that do not have a corresponding ToolMessage. Here are the first few of those tool calls: [{}].\n\nEvery tool call (LLM requesting to call a tool) in the message history MUST have a corresponding ToolMessage. INVALID_CHAT_HISTORY",
        shown.join(", ")
    )))
}

fn exec_ctx(ctx: &NodeCtx, name: &Option<String>) -> ExecutionContext {
    let mut e = ExecutionContext::new();
    e.run_id = ctx.config().run_id.clone();
    e.node_id = Some(ctx.node_name().to_string());
    e.agent_name = name.clone();
    e
}

fn pending_calls(state: &Value) -> Vec<Value> {
    let msgs = state.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
    let answered: HashSet<String> = msgs.iter().filter(|m| m.get("role").and_then(Value::as_str) == Some("tool")).filter_map(|m| m.get("tool_call_id").and_then(Value::as_str).map(str::to_string)).collect();
    let Some(ai) = msgs.iter().rev().find(|m| is_ai(m)) else { return Vec::new() };
    calls_of(ai).into_iter().filter(|c| c.get("id").and_then(Value::as_str).is_none_or(|i| !answered.contains(i))).collect()
}

fn dispatch(version: AgentVersion, state: &Value, calls: Vec<Value>) -> Route {
    match version {
        AgentVersion::V1 => Route::from(TOOLS),
        AgentVersion::V2 => Route::from(
            calls
                .iter()
                .map(|c| SendPacket::new(TOOLS, json!({"__type": TOOL_CALL_WITH_CONTEXT, "tool_call": call_json(c), "state": state})))
                .collect::<Vec<_>>(),
        ),
    }
}

/// Build the ReAct agent graph (spec 9.1).
///
/// State: `{"messages": [...]}` (add_messages reducer), plus `structured_response` with a
/// [`ResponseFormat`] and `llm_input_messages` with a pre-model hook. The agent node calls `model`
/// with the tool specs; while the answer has tool calls they run in the `tools` node and the loop
/// repeats. If fewer than two steps remain and the model still wants tools, the agent answers
/// "Sorry, need more steps to process this request." instead of hitting the recursion limit.
///
/// Tools tagged [`RETURN_DIRECT_TAG`] end the run right after they executed.
pub fn create_react_agent(model: Arc<dyn ChatModel>, tools: Vec<Arc<dyn Tool>>, opts: AgentOptions) -> Result<Pregel, GraphError> {
    let specs: Vec<nexura_core::ToolSpec> = tools.iter().map(|t| t.spec()).collect();
    let return_direct: Arc<HashSet<String>> = Arc::new(tools.iter().filter(|t| t.tags().iter().any(|x| x == RETURN_DIRECT_TAG)).map(|t| t.name()).collect());
    let has_tools = !tools.is_empty();
    let version = opts.version;
    let has_pre = opts.pre_model_hook.is_some();
    let has_post = opts.post_model_hook.is_some();
    let rf = opts.response_format.clone();

    let mut g = StateGraph::new().messages("messages");
    if has_pre {
        g = g.last_value(LLM_INPUT);
    }
    if rf.is_some() {
        g = g.last_value("structured_response");
    }

    // agent
    {
        let model = model.clone();
        let prompt = opts.prompt.clone();
        let name = opts.name.clone();
        let rd = return_direct.clone();
        let specs = specs.clone();
        g.add_node_fn(AGENT, move |state: Value, ctx: NodeCtx| {
            let (model, prompt, name, rd, specs) = (model.clone(), prompt.clone(), name.clone(), rd.clone(), specs.clone());
            async move {
                let source = state.get(LLM_INPUT).filter(|v| !v.is_null()).or_else(|| state.get("messages"));
                let history = parse_messages(source)?;
                validate_chat_history(&history)?;
                let input = match &prompt {
                    None => history,
                    Some(Prompt::System(s)) => std::iter::once(Message::system(s.clone())).chain(history).collect(),
                    Some(Prompt::Message(m)) => std::iter::once(m.clone()).chain(history).collect(),
                    Some(Prompt::Func(f)) => f(&state, &ctx),
                };
                let req = GenerationRequest::new(input).with_tools(specs);
                let ectx = exec_ctx(&ctx, &name);
                let streamed = if ctx.wants_stream(StreamMode::Messages) { stream_response(&model, req.clone(), &ectx, &ctx, &name).await? } else { None };
                let (resp, stream_id) = match streamed {
                    Some((r, id)) => (r, Some(id)),
                    None => (model.generate(req, &ectx).await.map_err(NodeError::from)?, None),
                };
                let mut msg = resp.message;
                if msg.role != Role::Assistant {
                    return Err(NodeError::failed("model returned a non-assistant message"));
                }
                msg.name = name.clone().or(msg.name);
                // streamed chunks carry `stream_id`; the complete message keeps it so clients can match them
                let id = stream_id.or_else(|| msg.id.clone()).or(resp.response_id).unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
                msg.id = Some(id.clone());
                let remaining = ctx.remaining_steps();
                let all_direct = !msg.tool_calls.is_empty() && msg.tool_calls.iter().all(|c| rd.contains(&c.name));
                if (remaining < 1 && all_direct) || (remaining < 2 && msg.has_tool_calls()) {
                    msg = Message::assistant(SORRY).with_id(id);
                    msg.name = name;
                }
                let v = serde_json::to_value(&msg).map_err(NodeError::from)?;
                ctx.stream_message(v.clone());
                Ok::<Value, NodeError>(json!({"messages": [v]}))
            }
        })?;
    }

    if has_tools {
        let node = ToolNode::new(tools.clone()).handle_errors(opts.handle_tool_errors.clone());
        g.add_node(TOOLS, node)?;
    }
    if let Some(h) = opts.pre_model_hook.clone() {
        g.add_node_fn(PRE, move |s: Value, c: NodeCtx| h(s, c))?;
    }
    if let Some(h) = opts.post_model_hook.clone() {
        g.add_node_fn(POST, move |s: Value, c: NodeCtx| h(s, c))?;
    }
    if let Some(rf) = rf.clone() {
        let model = model.clone();
        let name = opts.name.clone();
        g.add_node_fn(STRUCTURED, move |state: Value, ctx: NodeCtx| {
            let (model, rf, name) = (model.clone(), rf.clone(), name.clone());
            async move {
                let history = parse_messages(state.get("messages"))?;
                let input: Vec<Message> = rf.system_prompt.iter().map(|p| Message::system(p.clone())).chain(history).collect();
                let req = GenerationRequest::new(input).with_schema(rf.name.clone(), rf.schema.clone());
                let resp = model.generate(req, &exec_ctx(&ctx, &name)).await.map_err(NodeError::from)?;
                let text = resp.message.text().trim();
                let text = text.strip_prefix("```json").or_else(|| text.strip_prefix("```")).map(|t| t.trim_end_matches("```").trim()).unwrap_or(text);
                let value: Value = serde_json::from_str(text).map_err(|e| NodeError::from(NexuraError::OutputValidation(format!("structured response is not valid JSON: {e}"))))?;
                let errs = schema::validate(&rf.schema, &value);
                if !errs.is_empty() {
                    return Err(NodeError::from(NexuraError::OutputValidation(format!("structured response does not match the schema: {}", errs.join("; ")))));
                }
                Ok::<Value, NodeError>(json!({"structured_response": value}))
            }
        })?;
    }

    // edges
    let entry = if has_pre { PRE } else { AGENT };
    g.add_edge(START, entry)?;
    if has_pre {
        g.add_edge(PRE, AGENT)?;
    }
    let after_model: &'static str = if rf.is_some() { STRUCTURED } else { END };
    if has_post {
        g.add_edge(AGENT, POST)?;
        let has_rf = rf.is_some();
        g.add_conditional_edges(
            POST,
            move |state: &Value| {
                if has_tools {
                    let pending = pending_calls(state);
                    if !pending.is_empty() {
                        return dispatch(version, state, pending);
                    }
                    if last_message(state).and_then(|m| m.get("role")).and_then(Value::as_str) == Some("tool") {
                        return Route::from(entry);
                    }
                }
                Route::from(if has_rf { STRUCTURED } else { END })
            },
            None,
        )?;
    } else if has_tools {
        g.add_conditional_edges(
            AGENT,
            move |state: &Value| {
                let calls = last_message(state).filter(|m| is_ai(m)).map(calls_of).unwrap_or_default();
                if calls.is_empty() {
                    Route::from(after_model)
                } else {
                    dispatch(version, state, calls)
                }
            },
            None,
        )?;
    } else {
        g.add_edge(AGENT, after_model)?;
    }
    if rf.is_some() {
        g.add_edge(STRUCTURED, END)?;
    }
    if has_tools {
        if return_direct.is_empty() {
            g.add_edge(TOOLS, entry)?;
        } else {
            let rd = return_direct.clone();
            g.add_conditional_edges(
                TOOLS,
                move |state: &Value| {
                    // V2 tasks see their own call; V1 / merged views see trailing tool messages.
                    if state.get("tool_call").and_then(|c| c.get("name")).and_then(Value::as_str).is_some_and(|n| rd.contains(n)) {
                        return Route::from(END);
                    }
                    let msgs = state.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
                    for m in msgs.iter().rev() {
                        match m.get("role").and_then(Value::as_str) {
                            Some("tool") => {
                                if m.get("name").and_then(Value::as_str).is_some_and(|n| rd.contains(n)) {
                                    return Route::from(END);
                                }
                            }
                            Some("assistant") => {
                                if calls_of(m).iter().any(|c| c.get("name").and_then(Value::as_str).is_some_and(|n| rd.contains(n))) {
                                    return Route::from(END);
                                }
                                break;
                            }
                            _ => break,
                        }
                    }
                    Route::from(entry)
                },
                None,
            )?;
        }
    }

    let mut co = CompileOpts::new();
    if let Some(c) = opts.checkpointer {
        co = co.checkpointer(c);
    }
    if let Some(s) = opts.store {
        co = co.store(s);
    }
    if !opts.interrupt_before.is_empty() {
        co = co.interrupt_before(opts.interrupt_before);
    }
    if !opts.interrupt_after.is_empty() {
        co = co.interrupt_after(opts.interrupt_after);
    }
    if let Some(n) = opts.name {
        co = co.name(n);
    }
    g.compile(co)
}
