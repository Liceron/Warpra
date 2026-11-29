//! # warpra
//!
//! Stateful agent graphs in Rust: a superstep engine over named channels,
//! a [`StateGraph`] builder, checkpointing with time travel, human-in-the-loop interrupts,
//! subgraphs, a long-term store, streaming and a functional API.
//!
//! * [`channels`] - channel trait and kinds (`LastValue`, `Topic`, `BinaryOperatorAggregate`, ...).
//! * [`graph`] - [`StateGraph`] builder, reducers, `add_messages`, Mermaid export.
//! * [`pregel`] - the engine ([`Pregel`]), node context ([`NodeCtx`]) and state API.
//! * [`checkpoint`] - [`CheckpointSaver`] trait, [`InMemorySaver`], serializer, uuid6 ids.
//! * [`store`] - [`BaseStore`] and [`InMemoryStore`].
//! * [`stream`] - [`StreamEvent`] and [`StreamWriter`].
//! * [`func`] - [`Entrypoint`] and tasks.

#![warn(missing_docs)]

pub mod channels;
pub mod checkpoint;
pub mod error;
pub mod func;
pub mod graph;
pub mod pregel;
pub mod store;
pub mod stream;
pub mod types;

pub use channels::{
    AnyValue, BinaryOperatorAggregate, Channel, ChannelKind, EphemeralValue, LastValue, LastValueAfterFinish, NamedBarrierValue, Reducer, Topic, UntrackedValue,
};
pub use checkpoint::{
    Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver, CheckpointSource, CheckpointTuple, InMemorySaver, JsonSerde, ListQuery, PendingWrite, PruneStrategy,
    PythonCompatSerde, Serde,
};
pub use error::{ErrorKind, GraphBubbleUp, GraphError, NodeError, NodeTimeoutError, TimeoutKind, UnknownInterruptReason};
pub use func::{EntryResult, Entrypoint, TaskDef, TaskFuture, TaskOpts};
pub use graph::{add_messages, boxed, message_channel, remove_message, CompileOpts, NodeOpts, StateGraph, REMOVE_ALL_MESSAGES};
pub use pregel::{
    get_runtime, node_fn, typed_node, Cache, CheckpointerMode, ExecutionInfo, InMemoryCache, Node, NodeCtx, NodeFailure, Pregel, PregelTask, ReplayState, Runtime, StateSnapshot,
    StreamOpts, TaskState,
};
pub use pregel::StateUpdate;
pub use graph::draw::{GraphEdgeJson, GraphJson, GraphNodeJson};
pub use graph::GraphSchemas;
pub use store::{
    BaseStore, InMemoryStore, IndexConfig, Item, ListNamespacesOptions, ManualClock, PutIndex, PutTtl, SearchItem, SearchOptions, StoreOp, StoreResult, SystemClock, TTLConfig,
};
pub use stream::{StreamEvent, StreamWriter, ToolEvent};
pub use types::{
    consts, CachePolicy, Command, Dest, Durability, Goto, GraphInput, GraphOutput, Interrupt, Keys, NodeOutput, Nodes, Overwrite, RefreshOn, Resume, RetryOn,
    RetryPolicy, Route, RunConfig, StreamMode, TimeoutPolicy, Update, Version, END, START,
};
/// The `Send` dynamic fan-out packet. Exported under this name at the crate root so that
/// `use warpra::*` does not shadow the `Send` marker trait; the canonical path is
/// [`types::Send`].
pub use types::Send as SendPacket;
