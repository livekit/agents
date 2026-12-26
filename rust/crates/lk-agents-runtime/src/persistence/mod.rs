pub mod context;
pub mod session_binding;
pub mod session_checkpoint;
pub mod session_state;
pub mod snapshot;

pub(crate) fn cleanup_failed(
    partition_key: &str,
    cleanup: &str,
    result: Result<(), lk_agents_storage::StorageError>,
) {
    if let Err(error) = result {
        log::warn!(target: lk_agents_abi::LOG_TARGET, partition_key, (lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "{cleanup} failed after an earlier failure");
    }
}
