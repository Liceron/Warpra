//! [`Member`]: what a team is made of (an agent or another team) and [`TeamKind`].

use std::sync::Arc;

use super::{Drive, GroupChat, LoopAgent, ParallelAgent, RouterAgent, SequentialAgent, Supervisor};
use crate::agent::Agent;

/// Which kind of team a [`Member::Team`] is (the type name shown in diagrams and events).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TeamKind {
    /// [`SequentialAgent`].
    Sequential,
    /// [`ParallelAgent`].
    Parallel,
    /// [`LoopAgent`] with its iteration cap.
    Loop {
        /// Iteration cap.
        max_iterations: usize,
    },
    /// [`GroupChat`].
    GroupChat,
    /// [`RouterAgent`].
    Router,
    /// [`Supervisor`].
    Supervisor,
}

impl TeamKind {
    /// The type name (`"SequentialAgent"`, `"GroupChat"`, ...).
    pub fn type_name(self) -> &'static str {
        match self {
            TeamKind::Sequential => "SequentialAgent",
            TeamKind::Parallel => "ParallelAgent",
            TeamKind::Loop { .. } => "LoopAgent",
            TeamKind::GroupChat => "GroupChat",
            TeamKind::Router => "RouterAgent",
            TeamKind::Supervisor => "Supervisor",
        }
    }
}

/// A team that is a member of another team (build it with `Member::from(team)` or `.into()`).
#[derive(Clone)]
pub struct TeamNode {
    pub(crate) node: Arc<dyn Drive>,
}

impl std::fmt::Debug for TeamNode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TeamNode").field("name", &self.node.team_name()).field("kind", &self.node.kind()).finish()
    }
}

/// A member of a team: an [`Agent`] or a nested team. Member names are unique within one team
/// (case-insensitively).
#[derive(Clone, Debug)]
pub enum Member {
    /// An agent.
    Agent(Agent),
    /// A nested team.
    Team(TeamNode),
}

impl Member {
    /// Name of the agent or team.
    pub fn name(&self) -> String {
        match self {
            Member::Agent(a) => a.name(),
            Member::Team(t) => t.node.team_name(),
        }
    }

    /// Description of the agent or team (empty when none).
    pub fn description(&self) -> String {
        match self {
            Member::Agent(a) => a.description(),
            Member::Team(t) => t.node.team_description(),
        }
    }

    /// The agent, when this member is one.
    pub fn as_agent(&self) -> Option<&Agent> {
        match self {
            Member::Agent(a) => Some(a),
            Member::Team(_) => None,
        }
    }

    /// True for a nested team.
    pub fn is_team(&self) -> bool {
        matches!(self, Member::Team(_))
    }
}

impl From<Agent> for Member {
    fn from(a: Agent) -> Self {
        Member::Agent(a)
    }
}

impl From<&Agent> for Member {
    fn from(a: &Agent) -> Self {
        Member::Agent(a.clone())
    }
}

macro_rules! team_into_member {
    ($($t:ty),*) => {$(
        impl From<$t> for Member {
            fn from(t: $t) -> Self {
                Member::Team(TeamNode { node: Arc::new(t) })
            }
        }
    )*};
}
team_into_member!(SequentialAgent, ParallelAgent, LoopAgent, GroupChat, RouterAgent, Supervisor);
