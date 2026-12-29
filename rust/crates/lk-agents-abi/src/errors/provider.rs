use super::{CapturedError, HostError, HostErrorKind};
use crate::errors::api::{ApiError, ApiErrorKind, ErrorKind, ProviderSaid};

// A host exception is re-raised as the same object; `retryable` and `status_code` are copied out
// so `FallbackChain` decides without the GIL.

/// A provider failure, from either side of the seam.
// Clones share the side-table entry. Crossing to the host re-raises the original exception.
#[crate::host(error)]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ProviderError {
    /// A host failure plus the provider-specific metadata used by retry policy.
    #[error("{error}")]
    #[host(delegate = error)]
    Host {
        error: HostError,
        api_kind: Option<ApiErrorKind>,
        /// `APIError.kind`; `None` outside the taxonomy or when the object names none.
        error_kind: Option<ErrorKind>,
        retryable: bool,
        status_code: Option<i64>,
        /// `APIError.detail` and `APIStatusError.retry_after`.
        said: Option<Box<ProviderSaid>>,
    },
    /// A native provider's failure, its retry decided by its [`ErrorKind`].
    #[error("{0}")]
    #[host(delegate)]
    Local(#[from] ApiError),
}

/// A host failure outside the API taxonomy: raised as it was, never retried.
impl From<HostError> for ProviderError {
    fn from(error: HostError) -> Self {
        ProviderError::Host {
            error,
            api_kind: None,
            error_kind: None,
            retryable: false,
            status_code: None,
            said: None,
        }
    }
}

impl ProviderError {
    /// The same failure, no longer to be retried: whoever spent the budget already gave up.
    pub fn into_final(self) -> ProviderError {
        match self {
            ProviderError::Host { error, api_kind, error_kind, status_code, said, .. } => {
                ProviderError::Host {
                    error,
                    api_kind,
                    error_kind,
                    retryable: false,
                    status_code,
                    said,
                }
            }
            ProviderError::Local(error) => ProviderError::Local(error.into_final()),
        }
    }

    /// Scalar policy input. A host error outside the API taxonomy never grants a retry,
    /// even if foreign metadata includes a truthy retryable flag or a status code.
    pub fn attempt_error(&self) -> ApiError {
        match self {
            ProviderError::Local(error) => error.clone(),
            ProviderError::Host { error, api_kind, error_kind, retryable, status_code, said } => {
                ApiError {
                    kind: api_kind.unwrap_or(ApiErrorKind::Api),
                    error_kind: error_kind.unwrap_or(ErrorKind::Server),
                    message: error.message.clone(),
                    retryable: api_kind.is_some() && *retryable,
                    status_code: *status_code,
                    body: None,
                    request_id: None,
                    timeout: None,
                    cause: None,
                    said: said.clone(),
                }
            }
        }
    }

    /// Answerable with no GIL held.
    pub fn retryable(&self) -> bool {
        match self {
            ProviderError::Host { retryable, .. } => *retryable,
            ProviderError::Local(err) => err.retryable,
        }
    }

    /// The call was cancelled, not failed: the host cancelled it, or we closed the request.
    pub fn cancelled(&self) -> bool {
        self.api_kind() == Some(ApiErrorKind::Cancelled)
            || matches!(self, ProviderError::Host { error, .. } if error.kind == HostErrorKind::Cancelled)
    }

    /// `Some` only for a host exception.
    pub fn host_ref(&self) -> Option<CapturedError> {
        match self {
            ProviderError::Host { error, .. } => error.host_ref.clone(),
            ProviderError::Local(_) => None,
        }
    }

    /// `None` (outside the taxonomy) also means never retried.
    pub fn api_kind(&self) -> Option<ApiErrorKind> {
        match self {
            ProviderError::Host { api_kind, .. } => *api_kind,
            ProviderError::Local(err) => Some(err.kind),
        }
    }

    pub fn status_code(&self) -> Option<i64> {
        match self {
            ProviderError::Host { status_code, .. } => *status_code,
            ProviderError::Local(err) => err.status_code,
        }
    }

    pub fn message(&self) -> &str {
        match self {
            ProviderError::Host { error, .. } => &error.message,
            ProviderError::Local(err) => &err.message,
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[crate::host(error(kind = "RuntimeError"))]
pub enum PullError {
    /// `StreamStateError`: another pull is in flight.
    #[error("another pull of this stream is still in flight")]
    #[host(kind = "livekit.agents._bindings.StreamStateError")]
    Overlap,
    #[error(transparent)]
    #[host(delegate)]
    Failed(#[from] ProviderError),
}
