use super::{Answer, Operation};
use crate::a2a::TurnError;

#[derive(Debug)]
pub enum A2aTaskEffect {
    Execute { id: u64, operation: Operation },
    Finished(Result<Answer, TurnError>),
}
