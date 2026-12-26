//! GENERATED FILE -- DO NOT EDIT.
//!
//! Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the
//! `#[host(class)]` and declared `#[host(proxy)]` traits of `lk-agents-abi`.
//!
//! The `types` classes.

#![allow(clippy::too_many_arguments, reason = "a host signature takes the parameters it declares")]

use pyo3::prelude::*;

// Declared in rust/crates/lk-agents-abi/src/types/connect.rs.
type ConnectOptionsFunctionsImpl = <crate::generated::implementations::Selected as super::Implementations>::ConnectOptionsFunctions;

fn _extract_connect_options_functions_api_connect_options_check_max_retry(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ConnectOptionsFunctionsApiConnectOptionsCheckMaxRetryInput> {
    crate::py_values::number_from_py::<i64>(obj.as_any(), "max_retry")
}
type ConnectOptionsFunctionsApiConnectOptionsCheckMaxRetryInput = i64;

fn _extract_connect_options_functions_api_connect_options_check_retry_interval(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ConnectOptionsFunctionsApiConnectOptionsCheckRetryIntervalInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "retry_interval")
}
type ConnectOptionsFunctionsApiConnectOptionsCheckRetryIntervalInput = f64;

fn _extract_connect_options_functions_api_connect_options_check_pool_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ConnectOptionsFunctionsApiConnectOptionsCheckPoolTimeoutInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "pool_timeout")).map(Some)
    }
}
type ConnectOptionsFunctionsApiConnectOptionsCheckPoolTimeoutInput = ::std::option::Option<f64>;

fn _extract_connect_options_functions_api_connect_options_check_connect_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ConnectOptionsFunctionsApiConnectOptionsCheckConnectTimeoutInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "connect_timeout")).map(Some)
    }
}
type ConnectOptionsFunctionsApiConnectOptionsCheckConnectTimeoutInput = ::std::option::Option<f64>;

fn _extract_connect_options_functions_api_connect_options_check_write_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ConnectOptionsFunctionsApiConnectOptionsCheckWriteTimeoutInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "write_timeout")).map(Some)
    }
}
type ConnectOptionsFunctionsApiConnectOptionsCheckWriteTimeoutInput = ::std::option::Option<f64>;

fn _extract_connect_options_functions_api_connect_options_check_read_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ConnectOptionsFunctionsApiConnectOptionsCheckReadTimeoutInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "read_timeout")).map(Some)
    }
}
type ConnectOptionsFunctionsApiConnectOptionsCheckReadTimeoutInput = ::std::option::Option<f64>;

fn _extract_connect_options_functions_api_connect_options_check_total_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ConnectOptionsFunctionsApiConnectOptionsCheckTotalTimeoutInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "total_timeout")).map(Some)
    }
}
type ConnectOptionsFunctionsApiConnectOptionsCheckTotalTimeoutInput = ::std::option::Option<f64>;

fn _extract_connect_options_functions_api_retry_interval_retry_interval(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ConnectOptionsFunctionsApiRetryIntervalRetryIntervalInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "retry_interval")
}
type ConnectOptionsFunctionsApiRetryIntervalRetryIntervalInput = f64;

fn _extract_connect_options_functions_api_retry_interval_num_retries(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ConnectOptionsFunctionsApiRetryIntervalNumRetriesInput> {
    crate::py_values::number_from_py::<u32>(obj.as_any(), "num_retries")
}
type ConnectOptionsFunctionsApiRetryIntervalNumRetriesInput = u32;

/// The record as the host built it, checked at the boundary; the error names the field.
#[pyfunction]
#[pyo3(signature = (max_retry, retry_interval, pool_timeout, connect_timeout, write_timeout, read_timeout, total_timeout))]
pub fn api_connect_options_check(
    py: Python<'_>,
    #[pyo3(from_py_with = _extract_connect_options_functions_api_connect_options_check_max_retry)]
    max_retry: ConnectOptionsFunctionsApiConnectOptionsCheckMaxRetryInput,
    #[pyo3(from_py_with = _extract_connect_options_functions_api_connect_options_check_retry_interval)]
    retry_interval: ConnectOptionsFunctionsApiConnectOptionsCheckRetryIntervalInput,
    #[pyo3(from_py_with = _extract_connect_options_functions_api_connect_options_check_pool_timeout)]
    pool_timeout: ConnectOptionsFunctionsApiConnectOptionsCheckPoolTimeoutInput,
    #[pyo3(from_py_with = _extract_connect_options_functions_api_connect_options_check_connect_timeout)]
    connect_timeout: ConnectOptionsFunctionsApiConnectOptionsCheckConnectTimeoutInput,
    #[pyo3(from_py_with = _extract_connect_options_functions_api_connect_options_check_write_timeout)]
    write_timeout: ConnectOptionsFunctionsApiConnectOptionsCheckWriteTimeoutInput,
    #[pyo3(from_py_with = _extract_connect_options_functions_api_connect_options_check_read_timeout)]
    read_timeout: ConnectOptionsFunctionsApiConnectOptionsCheckReadTimeoutInput,
    #[pyo3(from_py_with = _extract_connect_options_functions_api_connect_options_check_total_timeout)]
    total_timeout: ConnectOptionsFunctionsApiConnectOptionsCheckTotalTimeoutInput,
) -> PyResult<()> {
    crate::py_calls::detached(py, || <ConnectOptionsFunctionsImpl as ::lk_agents_abi::types::connect::ConnectOptionsFunctions>::api_connect_options_check(max_retry, retry_interval, pool_timeout, connect_timeout, write_timeout, read_timeout, total_timeout)).map_err(|e: ::lk_agents_abi::ApiConnectOptionsError| <::lk_agents_abi::ApiConnectOptionsError as crate::py_errors::HostException>::to_py_err(&e))?;
    Ok(())
}

/// `APIConnectOptions.interval_for_retry` for the host's retry loops; only `retry_interval`
/// affects the answer.
#[pyfunction]
#[pyo3(signature = (retry_interval, num_retries))]
pub fn api_retry_interval(
    py: Python<'_>,
    #[pyo3(from_py_with = _extract_connect_options_functions_api_retry_interval_retry_interval)]
    retry_interval: ConnectOptionsFunctionsApiRetryIntervalRetryIntervalInput,
    #[pyo3(from_py_with = _extract_connect_options_functions_api_retry_interval_num_retries)]
    num_retries: ConnectOptionsFunctionsApiRetryIntervalNumRetriesInput,
) -> PyResult<f64> {
    let out = crate::py_calls::detached(py, || {
        <ConnectOptionsFunctionsImpl as ::lk_agents_abi::types::connect::ConnectOptionsFunctions>::api_retry_interval(retry_interval, num_retries)
    });
    ::pyo3::PyResult::Ok(out)
}

// Declared in rust/crates/lk-agents-abi/src/types/ids.rs.
type IdsImpl = <crate::generated::implementations::Selected as super::Implementations>::Ids;

/// A new id: `prefix` then twelve random characters.
#[pyfunction]
#[pyo3(signature = (prefix = "".to_owned()))]
pub fn shortuuid(py: Python<'_>, prefix: ::std::string::String) -> PyResult<::std::string::String> {
    crate::py_calls::check_pid()?;
    let out = crate::py_calls::detached(py, || {
        <IdsImpl as ::lk_agents_abi::types::ids::Ids>::shortuuid(prefix)
    });
    ::pyo3::PyResult::Ok(out)
}

// Declared in rust/crates/lk-agents-abi/src/types/provider.rs.
type ProviderAttemptsImpl =
    <crate::generated::implementations::Selected as super::Implementations>::ProviderAttempts;

fn _extract_provider_attempts_audio_taken_seconds(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ProviderAttemptsAudioTakenSecondsInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "seconds")
}
type ProviderAttemptsAudioTakenSecondsInput = f64;

/// The attempts of one host provider request (`livekit.agents.ProviderAttempts`).
///
/// `run()` drives them: it waits until an attempt may start, runs the host's attempt, races it
/// against the read and total deadlines, and on failure retries, raises or stops as the shared
/// attempt policy decides. Inside a session the session owns retries (`core = True`): `run()`
/// then runs exactly one attempt, still bounded by its deadlines.
///
/// The observation methods feed the read deadline while an attempt runs: a provider calls
/// `expect_response()` when it sent something that owes an answer, `progress()` when response
/// data arrived (heartbeats are not progress), `audio_received()` for synthesized audio and
/// `complete_response()` when nothing is owed any more.
#[pyclass(frozen, name = "ProviderAttempts", module = "livekit.agents")]
pub struct ProviderAttempts(pub(crate) ::std::sync::Arc<ProviderAttemptsImpl>);

#[pymethods]
impl ProviderAttempts {
    #[new]
    #[pyo3(signature = (kind, conn_options, host))]
    fn new(
        py: Python<'_>,
        kind: Bound<'_, PyAny>,
        conn_options: Bound<'_, PyAny>,
        host: Bound<'_, PyAny>,
    ) -> PyResult<ProviderAttempts> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let kind = crate::py_values::str_from_py(kind.as_any())?;
        let conn_options =
            crate::generated::records::connect::api_connect_options_from_py(conn_options.as_any())?;
        let host = crate::generated::types::AttemptHostProxy::from_host(host.as_any())?;
        let context = crate::py_calls::entered();
        let out = crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::new(
                &env,
                kind,
                conn_options,
                host,
                context,
            )
        })
        .map_err(|e: ::lk_agents_abi::ApiConnectOptionsError| {
            <::lk_agents_abi::ApiConnectOptionsError as crate::py_errors::HostException>::to_py_err(
                &e,
            )
        })?;
        ::pyo3::PyResult::Ok(ProviderAttempts(::std::sync::Arc::new(out)))
    }

    /// Whether the session owns retries; set before the request starts.
    #[getter]
    fn core(&self, py: Python<'_>) -> PyResult<bool> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::core(
                &self.0,
            )
        });
        ::pyo3::PyResult::Ok(out)
    }

    #[setter(core)]
    fn set_core(&self, py: Python<'_>, core: bool) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::set_core(
                &self.0, core,
            )
        });
        Ok(())
    }

    /// Run the request's attempts. Returns the successful attempt's value (`None` when the
    /// provider stopped the request, a 499); raises the attempt's own error when it is not
    /// retried, or `APIConnectionError` from the last error once the retries are exhausted.
    /// Each attempt runs under the caller's current span.
    fn run<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let cx = crate::py_calls::entry_cx()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let out = <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::run(&this, cx)
                .await.map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    out.map(|value| crate::py_objects::object_ref_to_py(py, value)).transpose()?,
                    py,
                )
            })
        })
    }

    /// A request was sent that owes a response; `final`: it was the last input.
    #[pyo3(signature = (*, r#final = false))]
    fn expect_response(&self, py: Python<'_>, r#final: bool) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::expect_response(&self.0, r#final)
        });
        Ok(())
    }

    /// The input ended: its final response is owed.
    fn input_ended(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::input_ended(&self.0)
        });
        Ok(())
    }

    /// Response data arrived: the read deadline restarts.
    fn progress(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::progress(
                &self.0,
            )
        });
        Ok(())
    }

    /// Synthesized audio arrived: it settles the first response, and after the final input it
    /// is progress.
    fn audio_received(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::audio_received(&self.0)
        });
        Ok(())
    }

    /// No response is outstanding: the read deadline disarms.
    fn complete_response(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::complete_response(&self.0)
        });
        Ok(())
    }

    /// A recognition event, for the stream's read deadline and transcript completion.
    #[pyo3(signature = (event))]
    fn observe(&self, py: Python<'_>, event: Bound<'_, PyAny>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let event = crate::generated::records::stt::speech_event_from_py(event.as_any())?;
        crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::observe(
                &self.0, event,
            )
        });
        Ok(())
    }

    /// Seconds of audio an attempt of a recognition took from its input, measured for a
    /// provider that does not report its own usage: the `RECOGNITION_USAGE` to send once
    /// 5 seconds accumulated.
    #[pyo3(signature = (seconds))]
    fn audio_taken<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = _extract_provider_attempts_audio_taken_seconds)]
        seconds: ProviderAttemptsAudioTakenSecondsInput,
    ) -> PyResult<::std::option::Option<Bound<'py, PyAny>>> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::audio_taken(&self.0, seconds)
        });
        out.map(|value| crate::generated::records::stt::speech_event_to_py(py, value)).transpose()
    }

    /// The `RECOGNITION_USAGE` of the audio taken since the last report, sent when an attempt
    /// ends, failed or not.
    fn unreported_usage<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<::std::option::Option<Bound<'py, PyAny>>> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::unreported_usage(&self.0)
        });
        out.map(|value| crate::generated::records::stt::speech_event_to_py(py, value)).transpose()
    }

    /// Whether retries were exhausted: `run()` then raised `APIConnectionError` from the last
    /// attempt's error, which the request's ending `error` event carries.
    #[getter]
    fn exhausted(&self, py: Python<'_>) -> PyResult<bool> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::exhausted(
                &self.0,
            )
        });
        ::pyo3::PyResult::Ok(out)
    }

    /// After `run()` was cancelled and the host cancelled its running attempt: wait until that
    /// attempt finished its cleanup, at most `cleanup_timeout` (a stalled cleanup is logged and
    /// keeps running). `_bindings.run_attempts` does both.
    fn settled<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let () = <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::settled(&this, )
                .await;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }

    /// How long a cancelled attempt's cleanup may take before it is reported as stalled.
    #[getter]
    fn cleanup_timeout(&self, py: Python<'_>) -> PyResult<f64> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ProviderAttemptsImpl as ::lk_agents_abi::types::provider::ProviderAttempts>::cleanup_timeout(&self.0)
        });
        ::pyo3::PyResult::Ok(out)
    }
}

// Wherever the host passes a `::lk_agents_abi::types::provider::ReadDeadline`, an instance of this class is itself.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::types::provider::ReadDeadline>(),
        read: |obj| match obj.cast::<ProviderAttempts>() {
            Ok(this) => {
                let native: ::std::sync::Arc<dyn ::lk_agents_abi::types::provider::ReadDeadline> = this.get().0.clone();
                Ok(crate::py_objects::Taken::Native(::std::boxed::Box::new(native)))
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/types/provider.rs.

/// [`::lk_agents_abi::types::provider::ProviderEvents`] over a host `livekit.agents._bindings.ProviderEvents`.
#[derive(Clone)]
pub struct ProviderEventsProxy {
    host: crate::py_objects::HostObject,
    /// The host's running loop and a copy of its context, captured when it was taken;
    /// none when taken with no running loop: each call then runs in its driving operation's.
    context: ::std::option::Option<::lk_agents_abi::utils::host_ref::HostRef>,
    /// The `notify` calls, delivered in order.
    notifier: crate::py_calls::Notifier,
}

impl ProviderEventsProxy {
    /// The events of `obj`, which they do not keep alive.
    pub fn weak(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::types::provider::ProviderEvents>> {
        Ok(::std::sync::Arc::new(Self::take(obj, None, false)?))
    }

    fn take(
        obj: &Bound<'_, PyAny>,
        context: ::std::option::Option<&::lk_agents_abi::utils::host_ref::HostRef>,
        owned: bool,
    ) -> PyResult<Self> {
        let host = match owned {
            true => crate::py_objects::HostObject::owned(obj),
            false => crate::py_objects::HostObject::weak(obj)?,
        };
        let context = match context {
            Some(context) => Some(::std::clone::Clone::clone(context)),
            None => crate::py_calls::proxy_context(obj.py()),
        };
        Ok(ProviderEventsProxy { host, context, notifier: ::std::default::Default::default() })
    }
}

impl ::lk_agents_abi::types::provider::ProviderEvents for ProviderEventsProxy {
    fn failed(&self, error: ::lk_agents_abi::errors::ProviderError, recoverable: bool) {
        if self.host.gone() {
            return;
        }
        let host = ::std::clone::Clone::clone(&self.host);
        let error_arg = error;
        let error_arg = match ::pyo3::Python::attach(
            |py| -> ::pyo3::PyResult<::pyo3::Py<::pyo3::PyAny>> {
                Ok((crate::py_errors::ExceptionValue::to_exception(error_arg, py)?).unbind())
            },
        ) {
            Ok(value) => value,
            Err(error) => {
                log::warn!(target: ::lk_agents_abi::LOG_TARGET, (::lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "ProviderEvents._core_failed failed");
                return;
            }
        };
        let recoverable_arg = recoverable;
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "ProviderEvents._core_failed",
            &crate::py_calls::calling_context(&self.context),
            &[],
            false,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] = [
                    error_arg.into_bound(py),
                    ::pyo3::IntoPyObjectExt::into_bound_py_any(recoverable_arg, py)?,
                ];
                Ok((
                    host.bind(py)?.getattr("_core_failed")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
    }
}

// Declared in rust/crates/lk-agents-abi/src/types/provider.rs.

/// [`::lk_agents_abi::types::provider::AttemptHost`] over a host `livekit.agents._bindings.AttemptHost`.
#[derive(Clone)]
pub struct AttemptHostProxy {
    host: crate::py_objects::HostObject,
    /// The host's running loop and a copy of its context, captured when it was taken;
    /// none when taken with no running loop: each call then runs in its driving operation's.
    context: ::std::option::Option<::lk_agents_abi::utils::host_ref::HostRef>,
    /// The `notify` calls, delivered in order.
    notifier: crate::py_calls::Notifier,
}

impl AttemptHostProxy {
    /// A registered native class as itself, any other host object behind this proxy, held weakly.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::types::provider::AttemptHost>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::types::provider::AttemptHost>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, false)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::types::provider::AttemptHost>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::types::provider::AttemptHost>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::types::provider::AttemptHost>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::types::provider::AttemptHost>(obj)?
            .is_some()
        {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `AttemptHost` is shared, never handed over to be owned",
            ));
        }
        Ok(::std::boxed::Box::new(Self::take(obj, None, true)?))
    }

    fn take(
        obj: &Bound<'_, PyAny>,
        context: ::std::option::Option<&::lk_agents_abi::utils::host_ref::HostRef>,
        owned: bool,
    ) -> PyResult<Self> {
        let host = match owned {
            true => crate::py_objects::HostObject::owned(obj),
            false => crate::py_objects::HostObject::weak(obj)?,
        };
        let context = match context {
            Some(context) => Some(::std::clone::Clone::clone(context)),
            None => crate::py_calls::proxy_context(obj.py()),
        };
        Ok(AttemptHostProxy { host, context, notifier: ::std::default::Default::default() })
    }
}

impl ::lk_agents_abi::types::provider::AttemptHost for AttemptHostProxy {
    fn attempt<'a>(
        &'a self,
        cx: &::lk_agents_abi::telemetry::Cx,
        context: &::lk_agents_abi::invoke::CallContext,
        cancel: ::std::sync::Arc<dyn ::lk_agents_abi::invoke::Cancellation>,
        retry: bool,
    ) -> ::lk_agents_abi::BoxFuture<
        'a,
        ::std::result::Result<
            ::std::option::Option<::lk_agents_abi::HostRef>,
            ::lk_agents_abi::errors::ProviderError,
        >,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let retry_arg = retry;
        let started = ::lk_agents_runtime::host::call_cancellable(
            &crate::py_calls::Entry,
            "AttemptHost._core_attempt",
            context,
            &[],
            cx,
            cancel,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [::pyo3::IntoPyObjectExt::into_bound_py_any(retry_arg, py)?];
                Ok((
                    host.bind(py)?.getattr("_core_attempt")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(context).cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let out = (context.as_ref().map(|context| out.returned_context(py, context)).transpose().and_then(|context| crate::py_calls::returning(context, || if o.is_none() { Ok(None) } else { (crate::py_objects::object_ref_from_py(o.as_any())).map(Some) }))).map_err(|e| <::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }

    fn produced(&self) -> ::std::result::Result<bool, ::lk_agents_abi::errors::HostError> {
        let host = ::std::clone::Clone::clone(&self.host);
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_produced")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::pyo3::Python::attach(|py| {
            let out = match out {
                Ok(out) => out,
                Err(e) => {
                    return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                }
            };
            let o = out.value.bind(py);
            let out = (o.extract::<bool>()).map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(out)
        })
    }

    fn settled(&self) -> ::std::result::Result<bool, ::lk_agents_abi::errors::HostError> {
        let host = ::std::clone::Clone::clone(&self.host);
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_settled")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::pyo3::Python::attach(|py| {
            let out = match out {
                Ok(out) => out,
                Err(e) => {
                    return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                }
            };
            let o = out.value.bind(py);
            let out = (o.extract::<bool>()).map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(out)
        })
    }

    fn retrying(&self, error: ::lk_agents_abi::errors::ProviderError) {
        if self.host.gone() {
            return;
        }
        let host = ::std::clone::Clone::clone(&self.host);
        let error_arg = error;
        let error_arg = match ::pyo3::Python::attach(
            |py| -> ::pyo3::PyResult<::pyo3::Py<::pyo3::PyAny>> {
                Ok((crate::py_errors::ExceptionValue::to_exception(error_arg, py)?).unbind())
            },
        ) {
            Ok(value) => value,
            Err(error) => {
                log::warn!(target: ::lk_agents_abi::LOG_TARGET, (::lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "AttemptHost._core_retrying failed");
                return;
            }
        };
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "AttemptHost._core_retrying",
            &crate::py_calls::calling_context(&self.context),
            &[],
            false,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] = [error_arg.into_bound(py)];
                Ok((
                    host.bind(py)?.getattr("_core_retrying")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
    }
}

impl crate::py_errors::HostException for ::lk_agents_abi::ApiConnectOptionsError {
    fn to_py_err(&self) -> ::pyo3::PyErr {
        ::pyo3::exceptions::PyValueError::new_err(::std::string::ToString::to_string(self))
    }
}
