//! GENERATED FILE -- DO NOT EDIT.
//!
//! Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the
//! `#[host(class)]` and declared `#[host(proxy)]` traits of `lk-agents-abi`.
//!
//! The `telemetry` classes.

#![allow(clippy::too_many_arguments, reason = "a host signature takes the parameters it declares")]

use pyo3::prelude::*;

// Declared in rust/crates/lk-agents-abi/src/telemetry/host.rs.
type CoreAttributionImpl =
    <crate::generated::implementations::Selected as super::Implementations>::HostAttribution;
type HostAttributionThreadOutput = ::std::option::Option<::std::string::String>;
type HostAttributionLogFieldsOutput =
    ::std::collections::BTreeMap<::std::string::String, ::std::string::String>;
type HostAttributionChannelOutput = ::std::option::Option<::std::string::String>;

/// Immutable attribution for host callbacks. The active native job controls routing.
#[pyclass(frozen, name = "_core_Attribution", module = "livekit.agents._core")]
pub struct CoreAttribution(pub(crate) ::std::sync::Arc<CoreAttributionImpl>);

#[pymethods]
impl CoreAttribution {
    #[new]
    fn new(py: Python<'_>) -> PyResult<CoreAttribution> {
        let out = py.detach(
            <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::new,
        );
        ::pyo3::PyResult::Ok(CoreAttribution(::std::sync::Arc::new(out)))
    }

    /// Forward a log emitted inside a native callback to its active recording.
    #[pyo3(signature = (record, span))]
    fn record_log(
        &self,
        py: Python<'_>,
        record: Bound<'_, PyAny>,
        span: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let record = crate::generated::records::cli::log_record_from_py(record.as_any())?;
        let span = span
            .map(|v| crate::generated::records::telemetry::span_context_from_py(v.as_any()))
            .transpose()?;
        py.detach(|| {
            <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::record_log(
                &self.0, record, span,
            )
        });
        Ok(())
    }

    #[pyo3(signature = (job, sdk_version))]
    fn for_job(
        &self,
        py: Python<'_>,
        job: Bound<'_, PyAny>,
        sdk_version: ::std::string::String,
    ) -> PyResult<CoreAttribution> {
        let job = crate::py_values::proto_job_from_py(job.as_any())?;
        let out = py.detach(|| {
            <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::for_job(
                &self.0,
                job,
                sdk_version,
            )
        });
        ::pyo3::PyResult::Ok(CoreAttribution(::std::sync::Arc::new(out)))
    }

    #[pyo3(signature = (thread))]
    fn with_thread(
        &self,
        py: Python<'_>,
        thread: ::std::option::Option<::std::string::String>,
    ) -> PyResult<CoreAttribution> {
        let out = py.detach(|| {
            <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::with_thread(
                &self.0, thread,
            )
        });
        ::pyo3::PyResult::Ok(CoreAttribution(::std::sync::Arc::new(out)))
    }

    #[pyo3(signature = (parent))]
    fn with_job_from(
        &self,
        py: Python<'_>,
        parent: PyRef<'_, CoreAttribution>,
    ) -> PyResult<CoreAttribution> {
        let parent = &*parent.0;
        let out = py.detach(|| <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::with_job_from(&self.0, parent));
        ::pyo3::PyResult::Ok(CoreAttribution(::std::sync::Arc::new(out)))
    }

    /// Compare dispatches by ownership, even when a job ID is reused.
    #[pyo3(signature = (parent))]
    fn same_job(&self, py: Python<'_>, parent: PyRef<'_, CoreAttribution>) -> PyResult<bool> {
        let parent = &*parent.0;
        let out = py.detach(|| {
            <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::same_job(
                &self.0, parent,
            )
        });
        ::pyo3::PyResult::Ok(out)
    }

    #[getter]
    fn report_job<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<::std::option::Option<Bound<'py, PyAny>>> {
        let out = py.detach(|| {
            <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::report_job(
                &self.0,
            )
        });
        out.map(|value| crate::generated::records::telemetry::report_job_to_py(py, value))
            .transpose()
    }

    #[getter]
    fn thread(&self, py: Python<'_>) -> PyResult<HostAttributionThreadOutput> {
        let out = py.detach(|| {
            <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::thread(
                &self.0,
            )
        });
        ::pyo3::PyResult::Ok(out)
    }

    #[getter]
    fn log_fields(&self, py: Python<'_>) -> PyResult<HostAttributionLogFieldsOutput> {
        let out = py.detach(|| {
            <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::log_fields(
                &self.0,
            )
        });
        ::pyo3::PyResult::Ok(out)
    }

    fn for_call(&self, py: Python<'_>) -> PyResult<CoreAttribution> {
        let out = py.detach(|| {
            <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::for_call(
                &self.0,
            )
        });
        ::pyo3::PyResult::Ok(CoreAttribution(::std::sync::Arc::new(out)))
    }

    fn for_text_run(&self, py: Python<'_>) -> PyResult<CoreAttribution> {
        let out = py.detach(|| <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::for_text_run(&self.0));
        ::pyo3::PyResult::Ok(CoreAttribution(::std::sync::Arc::new(out)))
    }

    #[pyo3(signature = (channel))]
    fn for_request(
        &self,
        py: Python<'_>,
        channel: ::std::option::Option<::std::string::String>,
    ) -> PyResult<CoreAttribution> {
        let out = py.detach(|| {
            <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::for_request(
                &self.0, channel,
            )
        });
        ::pyo3::PyResult::Ok(CoreAttribution(::std::sync::Arc::new(out)))
    }

    #[getter]
    fn channel(&self, py: Python<'_>) -> PyResult<HostAttributionChannelOutput> {
        let out = py.detach(|| {
            <CoreAttributionImpl as ::lk_agents_abi::telemetry::host::HostAttribution>::channel(
                &self.0,
            )
        });
        ::pyo3::PyResult::Ok(out)
    }
}

// Declared in rust/crates/lk-agents-abi/src/telemetry/host.rs.
type TelemetrySpanImpl =
    <crate::generated::implementations::Selected as super::Implementations>::HostSpan;

fn _extract_host_span_new_start_time(
    obj: &Bound<'_, PyAny>,
) -> PyResult<HostSpanNewStartTimeInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<u64>(obj.as_any(), "start_time")).map(Some)
    }
}
type HostSpanNewStartTimeInput = ::std::option::Option<u64>;

fn _extract_host_span_add_event_timestamp(
    obj: &Bound<'_, PyAny>,
) -> PyResult<HostSpanAddEventTimestampInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<u64>(obj.as_any(), "timestamp")).map(Some)
    }
}
type HostSpanAddEventTimestampInput = ::std::option::Option<u64>;

fn _extract_host_span_end_end_time(obj: &Bound<'_, PyAny>) -> PyResult<HostSpanEndEndTimeInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<u64>(obj.as_any(), "end_time")).map(Some)
    }
}
type HostSpanEndEndTimeInput = ::std::option::Option<u64>;

/// A span started through the host's OpenTelemetry API (an application span, or a framework span
/// around host-only code). Ended once; recorded by the process's exporter.
#[pyclass(frozen, name = "TelemetrySpan", module = "livekit.agents._core")]
pub struct TelemetrySpan(pub(crate) ::std::sync::Arc<TelemetrySpanImpl>);

#[pymethods]
impl TelemetrySpan {
    /// A missing parent starts a trace. The SDK bridge supplies IDs for an existing span.
    #[new]
    #[pyo3(signature = (name, scope, *, parent = None, kind = None, start_time = None, ids = None, attribution = None))]
    fn new(
        py: Python<'_>,
        name: ::std::string::String,
        scope: ::std::string::String,
        parent: Option<Bound<'_, PyAny>>,
        kind: Option<Bound<'_, PyAny>>,
        #[pyo3(from_py_with = _extract_host_span_new_start_time)]
        start_time: HostSpanNewStartTimeInput,
        ids: Option<Bound<'_, PyAny>>,
        attribution: Option<Bound<'_, PyAny>>,
    ) -> PyResult<TelemetrySpan> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let parent = parent
            .map(|v| crate::generated::records::telemetry::span_context_from_py(v.as_any()))
            .transpose()?;
        let kind = kind
            .map(|v| crate::generated::native_enums::span_kind_from_py(v.as_any()))
            .transpose()?;
        let ids = ids
            .map(|v| crate::generated::records::telemetry::span_context_from_py(v.as_any()))
            .transpose()?;
        let attribution = attribution
            .map(|v| {
                v.cast::<super::telemetry::CoreAttribution>()
                    .map(|value| ::std::sync::Arc::clone(&value.get().0))
                    .map_err(::pyo3::PyErr::from)
            })
            .transpose()?;
        let out = py.detach(|| {
            <TelemetrySpanImpl as ::lk_agents_abi::telemetry::host::HostSpan>::new(
                &env,
                name,
                scope,
                parent,
                kind,
                start_time,
                ids,
                attribution,
            )
        });
        ::pyo3::PyResult::Ok(TelemetrySpan(::std::sync::Arc::new(out)))
    }

    #[getter]
    fn context<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let out = py.detach(|| {
            <TelemetrySpanImpl as ::lk_agents_abi::telemetry::host::HostSpan>::context(&self.0)
        });
        crate::generated::records::telemetry::span_context_to_py(py, out)
    }

    /// Whether the span has not ended.
    fn is_recording(&self, py: Python<'_>) -> PyResult<bool> {
        crate::py_calls::check_pid()?;
        let out = py.detach(|| {
            <TelemetrySpanImpl as ::lk_agents_abi::telemetry::host::HostSpan>::is_recording(&self.0)
        });
        ::pyo3::PyResult::Ok(out)
    }

    /// `None` removes nothing and is ignored.
    #[pyo3(signature = (key, value))]
    fn set_attribute(
        &self,
        py: Python<'_>,
        key: ::std::string::String,
        value: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let value = crate::py_values::attribute_value_from_py(value.as_any())?;
        py.detach(|| {
            <TelemetrySpanImpl as ::lk_agents_abi::telemetry::host::HostSpan>::set_attribute(
                &self.0, key, value,
            )
        });
        Ok(())
    }

    /// Each attribute, as `set_attribute` sets it.
    #[pyo3(signature = (attributes))]
    fn set_attributes(&self, py: Python<'_>, attributes: Bound<'_, PyAny>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let attributes = crate::py_values::attributes_from_py(attributes.as_any())?;
        py.detach(|| {
            <TelemetrySpanImpl as ::lk_agents_abi::telemetry::host::HostSpan>::set_attributes(
                &self.0, attributes,
            )
        });
        Ok(())
    }

    #[pyo3(signature = (name, attributes = None, timestamp = None))]
    fn add_event(
        &self,
        py: Python<'_>,
        name: ::std::string::String,
        attributes: Option<Bound<'_, PyAny>>,
        #[pyo3(from_py_with = _extract_host_span_add_event_timestamp)]
        timestamp: HostSpanAddEventTimestampInput,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let attributes =
            attributes.map(|v| crate::py_values::attributes_from_py(v.as_any())).transpose()?;
        py.detach(|| {
            <TelemetrySpanImpl as ::lk_agents_abi::telemetry::host::HostSpan>::add_event(
                &self.0, name, attributes, timestamp,
            )
        });
        Ok(())
    }

    /// `description` is kept only with `Error`; `Ok` is final.
    #[pyo3(signature = (code, description = None))]
    fn set_status(
        &self,
        py: Python<'_>,
        code: Bound<'_, PyAny>,
        description: ::std::option::Option<::std::string::String>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let code = crate::generated::native_enums::status_code_from_py(code.as_any())?;
        py.detach(|| {
            <TelemetrySpanImpl as ::lk_agents_abi::telemetry::host::HostSpan>::set_status(
                &self.0,
                code,
                description,
            )
        });
        Ok(())
    }

    #[pyo3(signature = (name))]
    fn update_name(&self, py: Python<'_>, name: ::std::string::String) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        py.detach(|| {
            <TelemetrySpanImpl as ::lk_agents_abi::telemetry::host::HostSpan>::update_name(
                &self.0, name,
            )
        });
        Ok(())
    }

    /// Ends the span; later calls do nothing.
    #[pyo3(signature = (end_time = None))]
    fn end(
        &self,
        py: Python<'_>,
        #[pyo3(from_py_with = _extract_host_span_end_end_time)] end_time: HostSpanEndEndTimeInput,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        py.detach(|| {
            <TelemetrySpanImpl as ::lk_agents_abi::telemetry::host::HostSpan>::end(
                &self.0, end_time,
            )
        });
        Ok(())
    }
}

// Declared in rust/crates/lk-agents-abi/src/telemetry/host.rs.
type TelemetryImpl =
    <crate::generated::implementations::Selected as super::Implementations>::Telemetry;
type TelemetryCoreConversationKeysOutput = ::std::vec::Vec<::std::string::String>;

#[pyfunction]
pub fn _core_conversation_keys(py: Python<'_>) -> PyResult<TelemetryCoreConversationKeysOutput> {
    let out = py.detach(
        <TelemetryImpl as ::lk_agents_abi::telemetry::host::Telemetry>::_core_conversation_keys,
    );
    ::pyo3::PyResult::Ok(out)
}

/// Whether a GenAI attribute carries content in a hosted log.
#[pyfunction]
#[pyo3(signature = (key))]
pub fn _core_genai_content(py: Python<'_>, key: ::std::string::String) -> PyResult<bool> {
    let out = py.detach(|| {
        <TelemetryImpl as ::lk_agents_abi::telemetry::host::Telemetry>::_core_genai_content(key)
    });
    ::pyo3::PyResult::Ok(out)
}

#[pyfunction]
#[pyo3(signature = (sdk_version))]
pub fn _core_process_fields<'py>(
    py: Python<'py>,
    sdk_version: ::std::string::String,
) -> PyResult<Bound<'py, PyAny>> {
    let out = py.detach(|| {
        <TelemetryImpl as ::lk_agents_abi::telemetry::host::Telemetry>::_core_process_fields(
            sdk_version,
        )
    });
    crate::generated::records::telemetry::process_fields_to_py(py, out)
}

/// Starts the process's exporter, stamping `sdk_version`, with the application endpoint from
/// the `OTEL_EXPORTER_OTLP_*` environment, and the process's product statistics unless they
/// are opted out of. Later calls do nothing.
#[pyfunction]
#[pyo3(signature = (sdk_version, *, cloud_agent_id = None, deployment_id = None, python_version = None))]
pub fn _core_telemetry_install(
    py: Python<'_>,
    sdk_version: ::std::string::String,
    cloud_agent_id: ::std::option::Option<::std::string::String>,
    deployment_id: ::std::option::Option<::std::string::String>,
    python_version: ::std::option::Option<::std::string::String>,
) -> PyResult<()> {
    py.detach(|| {
        <TelemetryImpl as ::lk_agents_abi::telemetry::host::Telemetry>::_core_telemetry_install(
            sdk_version,
            cloud_agent_id,
            deployment_id,
            python_version,
        )
    });
    Ok(())
}

/// Send the process's spans and metrics to an OTLP/HTTP protobuf endpoint; arguments override
/// the `OTEL_EXPORTER_OTLP_*` environment.
#[pyfunction]
#[pyo3(signature = (*, endpoint = None, headers = None, metadata = None, allow_pii = None))]
pub fn configure(
    py: Python<'_>,
    endpoint: ::std::option::Option<::std::string::String>,
    headers: ::std::option::Option<
        ::std::collections::BTreeMap<::std::string::String, ::std::string::String>,
    >,
    metadata: Option<Bound<'_, PyAny>>,
    allow_pii: ::std::option::Option<bool>,
) -> PyResult<()> {
    let metadata = metadata
        .map(|v| {
            v.cast::<::pyo3::types::PyDict>().map_err(::pyo3::PyErr::from).and_then(|dict| {
                dict.iter()
                    .map(|(key, item)| {
                        Ok((
                            key.extract::<::std::string::String>()?,
                            crate::py_values::value_from_py(item.as_any(), "metadata")?,
                        ))
                    })
                    .collect::<PyResult<::std::collections::BTreeMap<_, _>>>()
            })
        })
        .transpose()?;
    py.detach(|| <TelemetryImpl as ::lk_agents_abi::telemetry::host::Telemetry>::_core_telemetry_configure(endpoint, headers, metadata, allow_pii)).map_err(|e: ::lk_agents_abi::telemetry::host::TelemetryConfigError| <::lk_agents_abi::telemetry::host::TelemetryConfigError as crate::py_errors::HostException>::to_py_err(&e))?;
    Ok(())
}

/// Records a span the application's OpenTelemetry SDK ended (the bridge of an SDK provider),
/// using the context captured when the span started.
#[pyfunction]
#[pyo3(signature = (span, *, attribution = None))]
pub fn _core_telemetry_export(
    py: Python<'_>,
    span: Bound<'_, PyAny>,
    attribution: Option<Bound<'_, PyAny>>,
) -> PyResult<()> {
    let span = crate::generated::records::telemetry::ended_span_from_py(span.as_any())?;
    let attribution = attribution
        .map(|v| {
            v.cast::<super::telemetry::CoreAttribution>()
                .map(|value| ::std::sync::Arc::clone(&value.get().0))
                .map_err(::pyo3::PyErr::from)
        })
        .transpose()?;
    py.detach(|| {
        <TelemetryImpl as ::lk_agents_abi::telemetry::host::Telemetry>::_core_telemetry_export(
            span,
            attribution,
        )
    });
    Ok(())
}

/// Whether model request and response messages and judge explanations are recorded.
#[pyfunction]
#[pyo3(signature = (enabled))]
pub fn set_capture_content(py: Python<'_>, enabled: bool) -> PyResult<()> {
    py.detach(|| {
        <TelemetryImpl as ::lk_agents_abi::telemetry::host::Telemetry>::_core_set_capture_content(
            enabled,
        )
    });
    Ok(())
}

/// The process-exit flush: every destination's queue, bounded.
#[pyfunction]
pub fn _core_telemetry_shutdown<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::future_into_py(py, async move {
        let () = <TelemetryImpl as ::lk_agents_abi::telemetry::host::Telemetry>::_core_telemetry_shutdown().await;
        Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
    })
}

// Declared in rust/crates/lk-agents-abi/src/telemetry/host.rs.
type CoreLoopWatchImpl =
    <crate::generated::implementations::Selected as super::Implementations>::LoopWatch;

fn _extract_loop_watch_new_os_thread(
    obj: &Bound<'_, PyAny>,
) -> PyResult<LoopWatchNewOsThreadInput> {
    crate::py_values::number_from_py::<u64>(obj.as_any(), "os_thread")
}
type LoopWatchNewOsThreadInput = u64;

/// One asyncio loop's stall watch: the loop's
/// own timer beats it every 20 ms; the process's detector records a beat 100 ms old as a stall,
/// with the loop thread's stack where it can be read. Beats take no lock.
#[pyclass(frozen, name = "_core_LoopWatch", module = "livekit.agents._core")]
pub struct CoreLoopWatch(pub(crate) ::std::sync::Arc<CoreLoopWatchImpl>);

#[pymethods]
impl CoreLoopWatch {
    /// Watches the loop running on OS thread `os_thread` (`threading.get_native_id()`); its
    /// stalls go under `parent` and count on `job`'s sessions. `whole_process`: the process runs
    /// this job alone (the process executor), so its other running Python threads join the job's
    /// profile; otherwise the profile holds the loop thread alone.
    #[new]
    #[pyo3(signature = (os_thread, *, parent = None, job = None, whole_process = false))]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = _extract_loop_watch_new_os_thread)]
        os_thread: LoopWatchNewOsThreadInput,
        parent: Option<Bound<'_, PyAny>>,
        job: Option<Bound<'_, PyAny>>,
        whole_process: bool,
    ) -> PyResult<CoreLoopWatch> {
        crate::py_calls::check_pid()?;
        let parent = parent
            .map(|v| crate::generated::records::telemetry::span_context_from_py(v.as_any()))
            .transpose()?;
        let job = job
            .map(|v| {
                v.cast::<super::telemetry::CoreAttribution>()
                    .map(|value| ::std::sync::Arc::clone(&value.get().0))
                    .map_err(::pyo3::PyErr::from)
            })
            .transpose()?;
        let out = py.detach(|| {
            <CoreLoopWatchImpl as ::lk_agents_abi::telemetry::host::LoopWatch>::new(
                os_thread,
                parent,
                job,
                whole_process,
            )
        });
        ::pyo3::PyResult::Ok(CoreLoopWatch(::std::sync::Arc::new(out)))
    }

    /// The loop ran.
    fn beat(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        py.detach(|| {
            <CoreLoopWatchImpl as ::lk_agents_abi::telemetry::host::LoopWatch>::beat(&self.0)
        });
        Ok(())
    }

    /// The loop is done; a stall in progress is recorded.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        py.detach(|| {
            <CoreLoopWatchImpl as ::lk_agents_abi::telemetry::host::LoopWatch>::close(&self.0)
        });
        Ok(())
    }
}

// Declared in rust/crates/lk-agents-abi/src/telemetry/report/mod.rs.
type SessionReportFunctionsImpl =
    <crate::generated::implementations::Selected as super::Implementations>::SessionReportFunctions;

/// The console's ``session_report.json``: the report's identity, events, options, timestamp,
/// audio recording, chat history (with timestamps) and usage (without absent fields), as
/// Python's ``json.dumps`` writes it.
#[pyfunction]
#[pyo3(signature = (report))]
pub fn session_report_json(
    py: Python<'_>,
    report: Bound<'_, PyAny>,
) -> PyResult<::std::string::String> {
    crate::py_calls::check_pid()?;
    let report = crate::generated::records::telemetry::session_report_from_py(report.as_any())?;
    let out = py.detach(|| <SessionReportFunctionsImpl as ::lk_agents_abi::telemetry::report::SessionReportFunctions>::session_report_json(report)).map_err(|e: ::lk_agents_abi::ToDictError| <::lk_agents_abi::ToDictError as crate::py_errors::HostException>::to_py_err(&e))?;
    ::pyo3::PyResult::Ok(out)
}

// Declared in rust/crates/lk-agents-abi/src/telemetry/report/mod.rs.
type TaggerImpl = <crate::generated::implementations::Selected as super::Implementations>::Tagger;
type TaggerOutcomeReasonOutput = ::std::option::Option<::std::string::String>;

/// Tag sessions with metadata for observability.
///
/// The Tagger allows adding string tags (key:value format) with optional
/// structured metadata to sessions. Tags and metadata are uploaded to
/// LiveKit Cloud at session end.
///
/// Example:
/// ```python
/// # Mark session as successful
/// ctx.tagger.success(reason="Task completed successfully")
///
/// # Mark session as failed
/// ctx.tagger.fail(reason="User hung up before completing booking")
///
/// # Add custom tags
/// ctx.tagger.add("voicemail:true")
/// ctx.tagger.add("language:es")
///
/// # Add tags with structured metadata
/// ctx.tagger.add(
///     "appointment:booked",
///     metadata={"slot_id": "abc123", "calendar": "cal.com"},
/// )
///
/// # Remove a tag
/// ctx.tagger.remove("voicemail:true")
/// ```
#[pyclass(name = "Tagger", module = "livekit.agents._core")]
pub struct Tagger(pub(crate) TaggerImpl);

#[pymethods]
impl Tagger {
    #[new]
    fn new(py: Python<'_>) -> PyResult<Tagger> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let out =
            py.detach(|| <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::new(&env));
        ::pyo3::PyResult::Ok(Tagger(out))
    }

    /// Mark the session as successful; ``reason`` is kept apart from the tag.
    #[pyo3(signature = (reason = None))]
    fn success(&mut self, reason: ::std::option::Option<::std::string::String>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::success(&mut self.0, reason);
        Ok(())
    }

    /// Mark the session as failed; ``reason`` is kept apart from the tag.
    #[pyo3(signature = (reason = None))]
    fn fail(&mut self, reason: ::std::option::Option<::std::string::String>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::fail(&mut self.0, reason);
        Ok(())
    }

    /// Add a ``key:value`` tag, with optional structured metadata.
    #[pyo3(signature = (tag, *, metadata = None))]
    fn add(
        &mut self,
        tag: ::std::string::String,
        metadata: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let metadata = metadata
            .map(|v| crate::py_values::value_from_py(v.as_any(), "metadata"))
            .transpose()?;
        <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::add(&mut self.0, tag, metadata);
        Ok(())
    }

    /// Remove a tag; removing an absent one does nothing.
    #[pyo3(signature = (tag))]
    fn remove(&mut self, tag: ::std::string::String) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::remove(&mut self.0, tag);
        Ok(())
    }

    /// The session's tags.
    #[getter]
    fn tags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let out = <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::tags(&self.0);
        ::pyo3::PyResult::Ok(
            ::pyo3::types::PyFrozenSet::new(
                py,
                out.into_iter()
                    .map(|x| ::pyo3::IntoPyObjectExt::into_bound_py_any(x, py))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any(),
        )
    }

    /// The tags in insertion order, with their metadata and when they were added.
    fn entries<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let out = <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::entries(&self.0);
        ::pyo3::PyResult::Ok(
            ::pyo3::types::PyList::new(
                py,
                out.into_iter()
                    .map(|x| crate::generated::records::telemetry::report_tag_to_py(py, x))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any(),
        )
    }

    /// The judgments recorded by judge groups.
    #[getter]
    fn evaluations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let out = <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::evaluations(&self.0);
        ::pyo3::PyResult::Ok(
            ::pyo3::types::PyList::new(
                py,
                out.into_iter()
                    .map(|x| crate::generated::records::telemetry::evaluation_record_to_py(py, x))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any(),
        )
    }

    /// ``"success"``, ``"fail"`` or ``None``.
    #[getter]
    fn outcome<'py>(&self, py: Python<'py>) -> PyResult<::std::option::Option<Bound<'py, PyAny>>> {
        crate::py_calls::check_pid()?;
        let out = <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::outcome(&self.0);
        out.map(|value| crate::generated::records::telemetry::outcome_to_py(py, value)).transpose()
    }

    /// The reason given with the outcome.
    #[getter]
    fn outcome_reason(&self) -> PyResult<TaggerOutcomeReasonOutput> {
        crate::py_calls::check_pid()?;
        let out =
            <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::outcome_reason(&self.0);
        ::pyo3::PyResult::Ok(out)
    }

    /// One judgment of a judge group's result: its ``lk.judge.<name>:<verdict>`` tag and record.
    #[pyo3(signature = (name, verdict, reasoning, instructions))]
    fn _core_record_judgment(
        &mut self,
        name: ::std::string::String,
        verdict: Bound<'_, PyAny>,
        reasoning: ::std::string::String,
        instructions: ::std::string::String,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let verdict = crate::py_values::str_from_py(verdict.as_any())?;
        <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::_core_record_judgment(
            &mut self.0,
            name,
            verdict,
            reasoning,
            instructions,
        );
        Ok(())
    }

    /// ``report`` with the session's tags, evaluations and outcome as of now.
    #[pyo3(signature = (report))]
    fn _core_stamp<'py>(
        &self,
        py: Python<'py>,
        report: Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let report = crate::generated::records::telemetry::session_report_from_py(report.as_any())?;
        let out = <TaggerImpl as ::lk_agents_abi::telemetry::report::Tagger>::_core_stamp(
            &self.0, report,
        );
        crate::generated::records::telemetry::session_report_to_py(py, out)
    }
}

impl crate::py_errors::HostException for ::lk_agents_abi::telemetry::host::TelemetryConfigError {
    fn to_py_err(&self) -> ::pyo3::PyErr {
        ::pyo3::exceptions::PyValueError::new_err(::std::string::ToString::to_string(self))
    }
}
