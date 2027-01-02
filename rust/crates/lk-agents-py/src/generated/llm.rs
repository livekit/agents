//! GENERATED FILE -- DO NOT EDIT.
//!
//! Written by `cargo run -p lk-agents-codegen -- --write` (in `rust/`) from the
//! `#[host(class)]` and declared `#[host(proxy)]` traits of `lk-agents-abi`.
//!
//! The `llm` classes.

#![allow(clippy::too_many_arguments, reason = "a host signature takes the parameters it declares")]

use pyo3::prelude::*;

// Declared in rust/crates/lk-agents-abi/src/llm/chat_context/mod.rs.
type ChatContextPlansImpl =
    <crate::generated::implementations::Selected as super::Implementations>::ChatContextPlans;
type ChatContextPlansCopyPlanOutput = ::std::vec::Vec<usize>;
type ChatContextPlansTruncatePlanOutput = ::std::option::Option<::std::vec::Vec<usize>>;

fn _extract_chat_context_plans_truncate_plan_max_items(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ChatContextPlansTruncatePlanMaxItemsInput> {
    crate::py_values::number_from_py::<i64>(obj.as_any(), "max_items")
}
type ChatContextPlansTruncatePlanMaxItemsInput = i64;
type ChatContextPlansRemoveInstructionsOutput = ::std::vec::Vec<usize>;

/// Decode a persisted protobuf ChatItem with the shared history codec.
#[pyfunction]
#[pyo3(signature = (payload))]
pub fn _core_payload_to_item<'py>(
    py: Python<'py>,
    payload: Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let payload = match crate::py_values::value_from_py(payload.as_any(), "payload")? {
        ::serde_json::Value::Object(map) => Ok(map),
        _ => Err(::pyo3::exceptions::PyTypeError::new_err(concat!("payload", ": expected a dict"))),
    }?;
    let out = crate::py_calls::detached(py, || <ChatContextPlansImpl as ::lk_agents_abi::llm::chat_context::ChatContextPlans>::_core_payload_to_item(payload)).map_err(|e: ::lk_agents_abi::storage::StorageError| <::lk_agents_abi::storage::StorageError as crate::py_errors::HostException>::to_py_err(&e))?;
    crate::generated::records::chat_items::chat_item_to_py(py, out)
}

/// `ChatContext.copy` as an index plan over the host's own items.
#[pyfunction]
#[pyo3(signature = (items, *, exclude_function_call = false, exclude_instructions = false, exclude_empty_message = false, exclude_handoff = false, exclude_config_update = false, tools = None))]
pub fn chat_ctx_copy_plan(
    py: Python<'_>,
    items: Bound<'_, PyAny>,
    exclude_function_call: bool,
    exclude_instructions: bool,
    exclude_empty_message: bool,
    exclude_handoff: bool,
    exclude_config_update: bool,
    tools: ::std::option::Option<::std::vec::Vec<::std::string::String>>,
) -> PyResult<ChatContextPlansCopyPlanOutput> {
    let items = items.try_iter().and_then(|items| {
        items
            .map(|item| {
                let item = item?;
                crate::generated::records::chat_items::chat_item_from_py(item.as_any())
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let out = crate::py_calls::detached(py, || {
        <ChatContextPlansImpl as ::lk_agents_abi::llm::chat_context::ChatContextPlans>::copy_plan(
            items,
            exclude_function_call,
            exclude_instructions,
            exclude_empty_message,
            exclude_handoff,
            exclude_config_update,
            tools,
        )
    });
    ::pyo3::PyResult::Ok(out)
}

/// `ChatContext.truncate` as an index plan; `None` when under the limit.
#[pyfunction]
#[pyo3(signature = (items, max_items))]
pub fn chat_ctx_truncate_plan(
    py: Python<'_>,
    items: Bound<'_, PyAny>,
    #[pyo3(from_py_with = _extract_chat_context_plans_truncate_plan_max_items)]
    max_items: ChatContextPlansTruncatePlanMaxItemsInput,
) -> PyResult<ChatContextPlansTruncatePlanOutput> {
    let items = items.try_iter().and_then(|items| {
        items
            .map(|item| {
                let item = item?;
                crate::generated::records::chat_items::chat_item_from_py(item.as_any())
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let out = crate::py_calls::detached(py, || {
        <ChatContextPlansImpl as ::lk_agents_abi::llm::chat_context::ChatContextPlans>::truncate_plan(items, max_items)
    });
    ::pyo3::PyResult::Ok(out)
}

/// `ChatContext.merge` as insertions, in order.
#[pyfunction]
#[pyo3(signature = (mine, theirs, *, exclude_function_call = false, exclude_instructions = false, exclude_config_update = false))]
pub fn chat_ctx_merge_plan<'py>(
    py: Python<'py>,
    mine: Bound<'_, PyAny>,
    theirs: Bound<'_, PyAny>,
    exclude_function_call: bool,
    exclude_instructions: bool,
    exclude_config_update: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let mine = mine.try_iter().and_then(|items| {
        items
            .map(|item| {
                let item = item?;
                crate::generated::records::chat_items::chat_item_from_py(item.as_any())
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let theirs = theirs.try_iter().and_then(|items| {
        items
            .map(|item| {
                let item = item?;
                crate::generated::records::chat_items::chat_item_from_py(item.as_any())
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let out = crate::py_calls::detached(py, || {
        <ChatContextPlansImpl as ::lk_agents_abi::llm::chat_context::ChatContextPlans>::merge_plan(
            mine,
            theirs,
            exclude_function_call,
            exclude_instructions,
            exclude_config_update,
        )
    });
    ::pyo3::PyResult::Ok(
        ::pyo3::types::PyList::new(
            py,
            out.into_iter()
                .map(|x| crate::generated::records::chat_diff::merge_insertion_to_py(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any(),
    )
}

/// `remove_instructions(chat_ctx)` as a plan: the positions of the rendered prompt's items,
/// ascending, given the items' ids.
#[pyfunction]
#[pyo3(signature = (item_ids))]
pub fn remove_instructions(
    py: Python<'_>,
    item_ids: ::std::vec::Vec<::std::string::String>,
) -> PyResult<ChatContextPlansRemoveInstructionsOutput> {
    let out = crate::py_calls::detached(py, || {
        <ChatContextPlansImpl as ::lk_agents_abi::llm::chat_context::ChatContextPlans>::remove_instructions(item_ids)
    });
    ::pyo3::PyResult::Ok(out)
}

// Declared in rust/crates/lk-agents-abi/src/llm/chat_context/mod.rs.
type ChatContextDiffsImpl =
    <crate::generated::implementations::Selected as super::Implementations>::ChatContextDiffs;

/// The operations turning ``old`` into ``new``.
#[pyfunction]
#[pyo3(signature = (old, new))]
pub fn compute_chat_ctx_diff<'py>(
    py: Python<'py>,
    old: Bound<'_, PyAny>,
    new: Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::check_pid()?;
    let old = old.try_iter().and_then(|items| {
        items
            .map(|item| {
                let item = item?;
                crate::generated::records::chat_items::chat_item_from_py(item.as_any())
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let new = new.try_iter().and_then(|items| {
        items
            .map(|item| {
                let item = item?;
                crate::generated::records::chat_items::chat_item_from_py(item.as_any())
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let out = crate::py_calls::detached(py, || {
        <ChatContextDiffsImpl as ::lk_agents_abi::llm::chat_context::ChatContextDiffs>::compute_chat_ctx_diff(old, new)
    });
    crate::generated::records::chat_diff::diff_ops_to_py(py, out)
}

// Declared in rust/crates/lk-agents-abi/src/llm/decisions.rs.
type DecisionToolsImpl =
    <crate::generated::implementations::Selected as super::Implementations>::DecisionTools;

#[pyfunction]
#[pyo3(signature = (items, include_context_events))]
pub fn decision_transcript(
    py: Python<'_>,
    items: Bound<'_, PyAny>,
    include_context_events: bool,
) -> PyResult<::std::string::String> {
    crate::py_calls::check_pid()?;
    let items = items.try_iter().and_then(|items| {
        items
            .map(|item| {
                let item = item?;
                crate::generated::records::chat_items::chat_item_from_py(item.as_any())
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let out = crate::py_calls::detached(py, || {
        <DecisionToolsImpl as ::lk_agents_abi::llm::decisions::DecisionTools>::decision_transcript(
            items,
            include_context_events,
        )
    });
    ::pyo3::PyResult::Ok(out)
}

#[pyfunction]
#[pyo3(signature = (capabilities, has_input, audio))]
pub fn decision_input(
    py: Python<'_>,
    capabilities: Bound<'_, PyAny>,
    has_input: bool,
    audio: bool,
) -> PyResult<()> {
    crate::py_calls::check_pid()?;
    let capabilities =
        crate::generated::records::decisions::decision_capabilities_from_py(capabilities.as_any())?;
    crate::py_calls::detached(py, || {
        <DecisionToolsImpl as ::lk_agents_abi::llm::decisions::DecisionTools>::decision_input(
            capabilities,
            has_input,
            audio,
        )
    })
    .map_err(|e: ::lk_agents_abi::errors::Invalid| {
        <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e)
    })?;
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (definition))]
pub fn decision_question<'py>(
    py: Python<'py>,
    definition: Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::check_pid()?;
    let definition = crate::generated::records::decisions::decision_from_py(definition.as_any())?;
    let out = crate::py_calls::detached(py, || {
        <DecisionToolsImpl as ::lk_agents_abi::llm::decisions::DecisionTools>::decision_question(
            definition,
        )
    });
    ::pyo3::PyResult::Ok(crate::py_values::extra_to_py(py, &out)?.into_any())
}

#[pyfunction]
#[pyo3(signature = (answers, invalid))]
pub fn decision_answers<'py>(
    py: Python<'py>,
    answers: Bound<'_, PyAny>,
    invalid: ::std::string::String,
) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::check_pid()?;
    let answers = match crate::py_values::value_from_py(answers.as_any(), "answers")? {
        ::serde_json::Value::Object(map) => Ok(map),
        _ => Err(::pyo3::exceptions::PyTypeError::new_err(concat!("answers", ": expected a dict"))),
    }?;
    let out = crate::py_calls::detached(py, || {
        <DecisionToolsImpl as ::lk_agents_abi::llm::decisions::DecisionTools>::decision_answers(
            answers, invalid,
        )
    });
    crate::generated::records::decisions::decision_response_to_py(py, out)
}

// Declared in rust/crates/lk-agents-abi/src/llm/decisions.rs.
type DecisionRequestImpl =
    <crate::generated::implementations::Selected as super::Implementations>::DecisionRequest;

#[pyclass(frozen, weakref, subclass, name = "DecisionRequest", module = "livekit.agents._core")]
pub struct DecisionRequest(pub(crate) ::std::sync::OnceLock<::std::sync::Arc<DecisionRequestImpl>>);

#[pymethods]
impl DecisionRequest {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, ::pyo3::types::PyTuple>,
        _kwargs: Option<&Bound<'_, ::pyo3::types::PyDict>>,
    ) -> Self {
        Self(::std::sync::OnceLock::new())
    }

    #[pyo3(signature = (batch, kinds))]
    fn __init__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        batch: Bound<'_, PyAny>,
        kinds: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let once =
            || ::pyo3::exceptions::PyRuntimeError::new_err("DecisionRequest.__init__ runs once");
        if slf.get().0.get().is_some() {
            return Err(once());
        }
        let env = crate::process::env();
        let batch =
            crate::generated::records::decision_request::decision_batch_from_py(batch.as_any())?;
        let kinds = kinds.try_iter().and_then(|items| {
            items
                .map(|item| {
                    let item = item?;
                    crate::generated::records::decisions::decision_kind_from_py(item.as_any())
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let out = crate::py_calls::detached(py, || {
            <DecisionRequestImpl as ::lk_agents_abi::llm::decisions::DecisionRequest>::new(
                &env, batch, kinds,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::Invalid| {
            <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        slf.get().0.set(::std::sync::Arc::new(out)).map_err(|_| once())
    }

    #[pyo3(signature = (model, conn_options))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        model: Bound<'_, PyAny>,
        conn_options: Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let cx = crate::py_calls::entry_cx()?;
        let model = crate::generated::llm::DecisionModelProxy::from_host(model.as_any())?;
        let conn_options =
            crate::generated::records::connect::api_connect_options_from_py(conn_options.as_any())?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let out = <DecisionRequestImpl as ::lk_agents_abi::llm::decisions::DecisionRequest>::evaluate(&this, cx, model, conn_options)
                .await.map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    crate::generated::records::decisions::decision_response_to_py(py, out)?,
                    py,
                )
            })
        })
    }
}

impl DecisionRequest {
    /// The implementation its `__init__` built.
    pub(crate) fn engine(&self) -> PyResult<&::std::sync::Arc<DecisionRequestImpl>> {
        self.0.get().ok_or_else(|| crate::py_objects::unbuilt("DecisionRequest"))
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/decisions.rs.
type FallbackDecisionImpl =
    <crate::generated::implementations::Selected as super::Implementations>::FallbackDecision;

fn _extract_fallback_decision_new_attempt_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackDecisionNewAttemptTimeoutInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "attempt_timeout")
}
type FallbackDecisionNewAttemptTimeoutInput = f64;

fn _extract_fallback_decision_new_max_retry_per_model(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackDecisionNewMaxRetryPerModelInput> {
    crate::py_values::number_from_py::<u32>(obj.as_any(), "max_retry_per_model")
}
type FallbackDecisionNewMaxRetryPerModelInput = u32;

fn _extract_fallback_decision_new_retry_interval(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackDecisionNewRetryIntervalInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "retry_interval")
}
type FallbackDecisionNewRetryIntervalInput = f64;

#[pyclass(frozen, weakref, subclass, name = "FallbackDecision", module = "livekit.agents._core")]
pub struct FallbackDecision(
    pub(crate) ::std::sync::OnceLock<::std::sync::Arc<FallbackDecisionImpl>>,
);

#[pymethods]
impl FallbackDecision {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, ::pyo3::types::PyTuple>,
        _kwargs: Option<&Bound<'_, ::pyo3::types::PyDict>>,
    ) -> Self {
        Self(::std::sync::OnceLock::new())
    }

    #[pyo3(signature = (models, attempt_timeout, max_retry_per_model, retry_interval))]
    fn __init__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        models: Bound<'_, PyAny>,
        #[pyo3(from_py_with = _extract_fallback_decision_new_attempt_timeout)]
        attempt_timeout: FallbackDecisionNewAttemptTimeoutInput,
        #[pyo3(from_py_with = _extract_fallback_decision_new_max_retry_per_model)]
        max_retry_per_model: FallbackDecisionNewMaxRetryPerModelInput,
        #[pyo3(from_py_with = _extract_fallback_decision_new_retry_interval)]
        retry_interval: FallbackDecisionNewRetryIntervalInput,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let once =
            || ::pyo3::exceptions::PyRuntimeError::new_err("FallbackDecision.__init__ runs once");
        if slf.get().0.get().is_some() {
            return Err(once());
        }
        let env = crate::process::env();
        let observer = crate::generated::llm::ChainObserverProxy::weak(slf.as_any())?;
        let models = models.try_iter().and_then(|items| {
            items
                .map(|item| {
                    let item = item?;
                    crate::generated::llm::DecisionModelProxy::from_host(item.as_any())
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let out = crate::py_calls::detached(py, || {
            <FallbackDecisionImpl as ::lk_agents_abi::llm::decisions::FallbackDecision>::new(
                &env,
                observer,
                models,
                attempt_timeout,
                max_retry_per_model,
                retry_interval,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::Invalid| {
            <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        slf.get().0.set(::std::sync::Arc::new(out)).map_err(|_| once())
    }

    #[getter]
    #[pyo3(name = "_core_chain_capabilities")]
    fn capabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <FallbackDecisionImpl as ::lk_agents_abi::llm::decisions::FallbackDecision>::capabilities(engine)
        });
        crate::generated::records::decisions::decision_capabilities_to_py(py, out)
    }

    #[getter]
    #[pyo3(name = "_core_active_index")]
    fn active_index(&self, py: Python<'_>) -> PyResult<usize> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <FallbackDecisionImpl as ::lk_agents_abi::llm::decisions::FallbackDecision>::active_index(engine)
        });
        ::pyo3::PyResult::Ok(out)
    }

    #[pyo3(name = "_core_native_evaluate")]
    #[pyo3(signature = (batch, conn_options))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        batch: Bound<'_, PyAny>,
        conn_options: Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let cx = crate::py_calls::entry_cx()?;
        let batch =
            crate::generated::records::decision_request::decision_batch_from_py(batch.as_any())?;
        let conn_options =
            crate::generated::records::connect::api_connect_options_from_py(conn_options.as_any())?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let out = <FallbackDecisionImpl as ::lk_agents_abi::llm::decisions::FallbackDecision>::evaluate(&this, cx, batch, conn_options)
                .await.map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    crate::generated::records::decisions::decision_response_to_py(py, out)?,
                    py,
                )
            })
        })
    }

    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let () = <FallbackDecisionImpl as ::lk_agents_abi::llm::decisions::FallbackDecision>::aclose(&this, )
                .await;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }
}

impl FallbackDecision {
    /// The implementation its `__init__` built.
    pub(crate) fn engine(&self) -> PyResult<&::std::sync::Arc<FallbackDecisionImpl>> {
        self.0.get().ok_or_else(|| crate::py_objects::unbuilt("FallbackDecision"))
    }
}

// Wherever the host passes a `::lk_agents_abi::llm::decisions::DecisionModel`, an instance of this class is itself once built.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::llm::decisions::DecisionModel>(),
        read: |obj| match obj.cast::<FallbackDecision>() {
            Ok(this) => {
                let engine = this.get().0.get().cloned().map(|engine| -> ::std::sync::Arc<dyn ::lk_agents_abi::llm::decisions::DecisionModel> { engine });
                crate::py_objects::built(obj, engine, "FallbackDecision")
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/duplex.rs.
type FixedGateImpl =
    <crate::generated::implementations::Selected as super::Implementations>::FixedGate;

fn _extract_fixed_gate_new_silence(obj: &Bound<'_, PyAny>) -> PyResult<FixedGateNewSilenceInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "silence")
}
type FixedGateNewSilenceInput = f64;

fn _extract_fixed_gate_new_activation_ratio(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FixedGateNewActivationRatioInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "activation_ratio")
}
type FixedGateNewActivationRatioInput = f64;

fn _extract_fixed_gate_new_deactivation_ratio(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FixedGateNewDeactivationRatioInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "deactivation_ratio")
}
type FixedGateNewDeactivationRatioInput = f64;

fn _extract_fixed_gate_new_min_silence_duration(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FixedGateNewMinSilenceDurationInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "min_silence_duration")
}
type FixedGateNewMinSilenceDurationInput = f64;

/// Opens on output that stands out from a silence the plugin already knows.
#[pyclass(frozen, name = "FixedGate", module = "livekit.agents.llm.duplex")]
pub struct FixedGate(pub(crate) ::std::sync::Arc<FixedGateImpl>);

#[pymethods]
impl FixedGate {
    #[new]
    #[pyo3(signature = (silence, *, activation_ratio = 3.0, deactivation_ratio = 1.8, min_silence_duration = 0.5))]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = _extract_fixed_gate_new_silence)] silence: FixedGateNewSilenceInput,
        #[pyo3(from_py_with = _extract_fixed_gate_new_activation_ratio)]
        activation_ratio: FixedGateNewActivationRatioInput,
        #[pyo3(from_py_with = _extract_fixed_gate_new_deactivation_ratio)]
        deactivation_ratio: FixedGateNewDeactivationRatioInput,
        #[pyo3(from_py_with = _extract_fixed_gate_new_min_silence_duration)]
        min_silence_duration: FixedGateNewMinSilenceDurationInput,
    ) -> PyResult<FixedGate> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <FixedGateImpl as ::lk_agents_abi::llm::duplex::FixedGate>::new(
                silence,
                activation_ratio,
                deactivation_ratio,
                min_silence_duration,
            )
        });
        ::pyo3::PyResult::Ok(FixedGate(::std::sync::Arc::new(out)))
    }

    /// True while the frame belongs to an open burst of output.
    #[pyo3(signature = (frame))]
    fn update(&self, py: Python<'_>, frame: Bound<'_, PyAny>) -> PyResult<bool> {
        crate::py_calls::check_pid()?;
        let frame = crate::generated::records::rtc_frames::audio_frame_from_py(frame.as_any())?;
        let out = crate::py_calls::detached(py, || {
            <FixedGateImpl as ::lk_agents_abi::llm::duplex::FixedGate>::update(&self.0, frame)
        })
        .map_err(|e: ::lk_agents_abi::errors::HostError| {
            <::lk_agents_abi::errors::HostError as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        ::pyo3::PyResult::Ok(out)
    }

    /// End the open burst, keeping whatever has been learned about the model.
    fn deactivate(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        crate::py_calls::detached(py, || {
            <FixedGateImpl as ::lk_agents_abi::llm::duplex::FixedGate>::deactivate(&self.0)
        });
        Ok(())
    }
}

// Wherever the host passes a `::lk_agents_abi::llm::duplex::AudioGate`, an instance of this class is itself.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::llm::duplex::AudioGate>(),
        read: |obj| match obj.cast::<FixedGate>() {
            Ok(this) => {
                let native: ::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::AudioGate> = this.get().0.clone();
                Ok(crate::py_objects::Taken::Native(::std::boxed::Box::new(native)))
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/duplex.rs.
type AdaptiveNoiseGateImpl =
    <crate::generated::implementations::Selected as super::Implementations>::AdaptiveNoiseGate;

fn _extract_adaptive_noise_gate_new_activation_ratio(
    obj: &Bound<'_, PyAny>,
) -> PyResult<AdaptiveNoiseGateNewActivationRatioInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "activation_ratio")
}
type AdaptiveNoiseGateNewActivationRatioInput = f64;

fn _extract_adaptive_noise_gate_new_deactivation_ratio(
    obj: &Bound<'_, PyAny>,
) -> PyResult<AdaptiveNoiseGateNewDeactivationRatioInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "deactivation_ratio")
}
type AdaptiveNoiseGateNewDeactivationRatioInput = f64;

fn _extract_adaptive_noise_gate_new_min_silence_duration(
    obj: &Bound<'_, PyAny>,
) -> PyResult<AdaptiveNoiseGateNewMinSilenceDurationInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "min_silence_duration")
}
type AdaptiveNoiseGateNewMinSilenceDurationInput = f64;

fn _extract_adaptive_noise_gate_new_window(
    obj: &Bound<'_, PyAny>,
) -> PyResult<AdaptiveNoiseGateNewWindowInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "window")
}
type AdaptiveNoiseGateNewWindowInput = f64;

/// Opens on output that stands out from the model's own silence: the floor is the quietest
/// `min_silence_duration` stretch it produced while not speaking, within `window`.
#[pyclass(frozen, name = "AdaptiveNoiseGate", module = "livekit.agents.llm.duplex")]
pub struct AdaptiveNoiseGate(pub(crate) ::std::sync::Arc<AdaptiveNoiseGateImpl>);

#[pymethods]
impl AdaptiveNoiseGate {
    #[new]
    #[pyo3(signature = (*, activation_ratio = 3.0, deactivation_ratio = 1.8, min_silence_duration = 0.5, window = 10.0))]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = _extract_adaptive_noise_gate_new_activation_ratio)] activation_ratio: AdaptiveNoiseGateNewActivationRatioInput,
        #[pyo3(from_py_with = _extract_adaptive_noise_gate_new_deactivation_ratio)]
        deactivation_ratio: AdaptiveNoiseGateNewDeactivationRatioInput,
        #[pyo3(from_py_with = _extract_adaptive_noise_gate_new_min_silence_duration)]
        min_silence_duration: AdaptiveNoiseGateNewMinSilenceDurationInput,
        #[pyo3(from_py_with = _extract_adaptive_noise_gate_new_window)]
        window: AdaptiveNoiseGateNewWindowInput,
    ) -> PyResult<AdaptiveNoiseGate> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <AdaptiveNoiseGateImpl as ::lk_agents_abi::llm::duplex::AdaptiveNoiseGate>::new(
                activation_ratio,
                deactivation_ratio,
                min_silence_duration,
                window,
            )
        });
        ::pyo3::PyResult::Ok(AdaptiveNoiseGate(::std::sync::Arc::new(out)))
    }

    /// True while the frame belongs to an open burst of output.
    #[pyo3(signature = (frame))]
    fn update(&self, py: Python<'_>, frame: Bound<'_, PyAny>) -> PyResult<bool> {
        crate::py_calls::check_pid()?;
        let frame = crate::generated::records::rtc_frames::audio_frame_from_py(frame.as_any())?;
        let out = crate::py_calls::detached(py, || {
            <AdaptiveNoiseGateImpl as ::lk_agents_abi::llm::duplex::AdaptiveNoiseGate>::update(
                &self.0, frame,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::HostError| {
            <::lk_agents_abi::errors::HostError as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        ::pyo3::PyResult::Ok(out)
    }

    /// End the open burst, keeping whatever has been learned about the model.
    fn deactivate(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        crate::py_calls::detached(py, || {
            <AdaptiveNoiseGateImpl as ::lk_agents_abi::llm::duplex::AdaptiveNoiseGate>::deactivate(
                &self.0,
            )
        });
        Ok(())
    }
}

// Wherever the host passes a `::lk_agents_abi::llm::duplex::AudioGate`, an instance of this class is itself.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::llm::duplex::AudioGate>(),
        read: |obj| match obj.cast::<AdaptiveNoiseGate>() {
            Ok(this) => {
                let native: ::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::AudioGate> = this.get().0.clone();
                Ok(crate::py_objects::Taken::Native(::std::boxed::Box::new(native)))
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/duplex.rs.
type DuplexInputImpl =
    <crate::generated::implementations::Selected as super::Implementations>::DuplexInput;

/// `_core.DuplexInput`: a duplex session's input. The engine pushes the caller's audio, the plugin
/// pulls it; a plugin more than 250 ms behind skips to the newest audio after a gap.
#[pyclass(frozen, name = "DuplexInput", module = "livekit.agents._core")]
pub struct DuplexInput(pub(crate) ::std::sync::Arc<DuplexInputImpl>);

#[pymethods]
impl DuplexInput {
    #[new]
    fn new(py: Python<'_>) -> PyResult<DuplexInput> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let out = crate::py_calls::detached(py, || {
            <DuplexInputImpl as ::lk_agents_abi::llm::duplex::DuplexInput>::new(&env)
        });
        ::pyo3::PyResult::Ok(DuplexInput(::std::sync::Arc::new(out)))
    }

    #[pyo3(signature = (frame))]
    fn push(&self, py: Python<'_>, frame: Bound<'_, PyAny>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let frame = crate::generated::records::rtc_frames::audio_frame_from_py(frame.as_any())?;
        crate::py_calls::detached(py, || {
            <DuplexInputImpl as ::lk_agents_abi::llm::duplex::DuplexInput>::push(&self.0, frame)
        });
        Ok(())
    }

    /// Queued after the audio pushed so far; raises when the plugin stopped pulling.
    #[pyo3(signature = (muted))]
    fn mute(&self, py: Python<'_>, muted: bool) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        crate::py_calls::detached(py, || {
            <DuplexInputImpl as ::lk_agents_abi::llm::duplex::DuplexInput>::mute(&self.0, muted)
        })
        .map_err(|e: ::lk_agents_abi::errors::ApiError| {
            <::lk_agents_abi::errors::ApiError as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        Ok(())
    }

    /// Drops the queued audio: what is pulled next is the newest.
    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        crate::py_calls::detached(py, || {
            <DuplexInputImpl as ::lk_agents_abi::llm::duplex::DuplexInput>::flush(&self.0)
        })
        .map_err(|e: ::lk_agents_abi::errors::ApiError| {
            <::lk_agents_abi::errors::ApiError as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        Ok(())
    }

    fn __aiter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            match <DuplexInputImpl as ::lk_agents_abi::llm::duplex::DuplexInput>::next(&this).await.map_err(|e: ::lk_agents_abi::errors::ApiError| <::lk_agents_abi::errors::ApiError as crate::py_errors::HostException>::to_py_err(&e))? {
                Some(out) => Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any(crate::generated::records::duplex::duplex_input_item_to_py(py, out)?, py)),
                None => Err(::pyo3::exceptions::PyStopAsyncIteration::new_err(())),
            }
        })
    }
}

// Wherever the host passes a `::lk_agents_abi::llm::duplex::DuplexInputQueue`, an instance of this class is itself.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::llm::duplex::DuplexInputQueue>(),
        read: |obj| match obj.cast::<DuplexInput>() {
            Ok(this) => {
                let native: ::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::DuplexInputQueue> = this.get().0.clone();
                Ok(crate::py_objects::Taken::Native(::std::boxed::Box::new(native)))
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/duplex.rs.
type DuplexRealtimeModelImpl =
    <crate::generated::implementations::Selected as super::Implementations>::DuplexRealtimeModel;

fn _extract_duplex_realtime_model_new_audio_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<DuplexRealtimeModelNewAudioTimeoutInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "audio_timeout")
}
type DuplexRealtimeModelNewAudioTimeoutInput = f64;

/// `DuplexRealtimeAdapter`'s engine, the session's realtime model when handed to it.
#[pyclass(frozen, weakref, subclass, name = "DuplexRealtimeModel", module = "livekit.agents._core")]
pub struct DuplexRealtimeModel(
    pub(crate) ::std::sync::OnceLock<::std::sync::Arc<DuplexRealtimeModelImpl>>,
);

#[pymethods]
impl DuplexRealtimeModel {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, ::pyo3::types::PyTuple>,
        _kwargs: Option<&Bound<'_, ::pyo3::types::PyDict>>,
    ) -> Self {
        Self(::std::sync::OnceLock::new())
    }

    /// Each session's gate is `gate`'s, else the model's own, else the adaptive gate.
    /// `audio_timeout`: how long to wait for the next frame before the output counts as finished.
    #[pyo3(signature = (duplex_model, *, gate = None, audio_timeout = 0.8))]
    fn __init__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        duplex_model: Bound<'_, PyAny>,
        gate: Option<Bound<'_, PyAny>>,
        #[pyo3(from_py_with = _extract_duplex_realtime_model_new_audio_timeout)]
        audio_timeout: DuplexRealtimeModelNewAudioTimeoutInput,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let once = || {
            ::pyo3::exceptions::PyRuntimeError::new_err("DuplexRealtimeModel.__init__ runs once")
        };
        if slf.get().0.get().is_some() {
            return Err(once());
        }
        let env = crate::process::env();
        let duplex_model =
            crate::generated::llm::DuplexHostProxy::from_host(duplex_model.as_any())?;
        let gate = gate
            .map(|v| crate::generated::llm::AudioGateFactoryProxy::from_host(v.as_any()))
            .transpose()?;
        let out = crate::py_calls::detached(py, || {
            <DuplexRealtimeModelImpl as ::lk_agents_abi::llm::duplex::DuplexRealtimeModel>::new(
                &env,
                duplex_model,
                gate,
                audio_timeout,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::HostError| {
            <::lk_agents_abi::errors::HostError as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        slf.get().0.set(::std::sync::Arc::new(out)).map_err(|_| once())
    }

    /// The realtime capabilities the model runs under.
    #[getter]
    fn capabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <DuplexRealtimeModelImpl as ::lk_agents_abi::llm::duplex::DuplexRealtimeModel>::capabilities(engine)
        });
        crate::generated::records::realtime::realtime_capabilities_to_py(py, out)
    }
}

impl DuplexRealtimeModel {
    /// The implementation its `__init__` built.
    pub(crate) fn engine(&self) -> PyResult<&::std::sync::Arc<DuplexRealtimeModelImpl>> {
        self.0.get().ok_or_else(|| crate::py_objects::unbuilt("DuplexRealtimeModel"))
    }
}

// Wherever the host passes a `::lk_agents_abi::Realtime`, an instance of this class is itself once built.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::Realtime>(),
        read: |obj| match obj.cast::<DuplexRealtimeModel>() {
            Ok(this) => {
                let engine = this.get().0.get().cloned().map(|engine| -> ::std::sync::Arc<dyn ::lk_agents_abi::Realtime> { engine });
                crate::py_objects::built(obj, engine, "DuplexRealtimeModel")
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/fallback.rs.
type FallbackLlmImpl =
    <crate::generated::implementations::Selected as super::Implementations>::FallbackLlm;

fn _extract_fallback_llm_new_attempt_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackLlmNewAttemptTimeoutInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "attempt_timeout")
}
type FallbackLlmNewAttemptTimeoutInput = f64;

fn _extract_fallback_llm_new_max_retry_per_llm(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackLlmNewMaxRetryPerLlmInput> {
    crate::py_values::number_from_py::<u32>(obj.as_any(), "max_retry_per_llm")
}
type FallbackLlmNewMaxRetryPerLlmInput = u32;

fn _extract_fallback_llm_new_retry_interval(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackLlmNewRetryIntervalInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "retry_interval")
}
type FallbackLlmNewRetryIntervalInput = f64;

/// The native LLM chain behind `llm.FallbackAdapter`. Runtime owns its live providers and tasks.
#[pyclass(frozen, weakref, subclass, name = "FallbackLlm", module = "livekit.agents._core")]
pub struct FallbackLlm(pub(crate) ::std::sync::OnceLock<::std::sync::Arc<FallbackLlmImpl>>);

#[pymethods]
impl FallbackLlm {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, ::pyo3::types::PyTuple>,
        _kwargs: Option<&Bound<'_, ::pyo3::types::PyDict>>,
    ) -> Self {
        Self(::std::sync::OnceLock::new())
    }

    /// `llm` in order; `observer` hears the chain's availability and failures.
    #[pyo3(signature = (llm, *, attempt_timeout = 5.0, max_retry_per_llm = 0, retry_interval = 0.5, sticky = false))]
    fn __init__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        llm: Bound<'_, PyAny>,
        #[pyo3(from_py_with = _extract_fallback_llm_new_attempt_timeout)]
        attempt_timeout: FallbackLlmNewAttemptTimeoutInput,
        #[pyo3(from_py_with = _extract_fallback_llm_new_max_retry_per_llm)]
        max_retry_per_llm: FallbackLlmNewMaxRetryPerLlmInput,
        #[pyo3(from_py_with = _extract_fallback_llm_new_retry_interval)]
        retry_interval: FallbackLlmNewRetryIntervalInput,
        sticky: bool,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let once = || ::pyo3::exceptions::PyRuntimeError::new_err("FallbackLlm.__init__ runs once");
        if slf.get().0.get().is_some() {
            return Err(once());
        }
        let env = crate::process::env();
        let label = crate::py_objects::class_label(slf.as_any())?;
        let observer = crate::generated::llm::ChainObserverProxy::weak(slf.as_any())?;
        let llm = llm.try_iter().and_then(|items| {
            items
                .map(|item| {
                    let item = item?;
                    crate::generated::llm::LlmProxy::from_host(item.as_any())
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let out = crate::py_calls::detached(py, || {
            <FallbackLlmImpl as ::lk_agents_abi::llm::fallback::FallbackLlm>::new(
                &env,
                label,
                observer,
                llm,
                attempt_timeout,
                max_retry_per_llm,
                retry_interval,
                sticky,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::Invalid| {
            <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        slf.get().0.set(::std::sync::Arc::new(out)).map_err(|_| once())
    }

    /// Which entry most recently served, as a position in the host's list.
    #[getter]
    #[pyo3(name = "_core_active_index")]
    fn active_index(&self, py: Python<'_>) -> PyResult<usize> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <FallbackLlmImpl as ::lk_agents_abi::llm::fallback::FallbackLlm>::active_index(engine)
        });
        ::pyo3::PyResult::Ok(out)
    }

    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let () =
                <FallbackLlmImpl as ::lk_agents_abi::llm::fallback::FallbackLlm>::aclose(&this)
                    .await;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }

    /// A completion of the host `chat_ctx`, offering `tools`; the chain picks an entry on the
    /// first pull.
    #[pyo3(name = "_core_native_chat")]
    #[pyo3(signature = (*, chat_ctx, tools = None, parallel_tool_calls = None, tool_choice = None, extra_kwargs = None, conn_options = None))]
    fn chat<'py>(
        &self,
        py: Python<'py>,
        chat_ctx: Bound<'_, PyAny>,
        tools: Option<Bound<'_, PyAny>>,
        parallel_tool_calls: ::std::option::Option<bool>,
        tool_choice: Option<Bound<'_, PyAny>>,
        extra_kwargs: Option<Bound<'_, PyAny>>,
        conn_options: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let cx = crate::py_calls::entry_cx()?;
        let chat_ctx =
            crate::generated::records::llm_fallback::host_chat_context_from_py(chat_ctx.as_any())?;
        let tools = tools
            .map(|v| crate::generated::records::llm_fallback::host_tools_from_py(v.as_any()))
            .transpose()?;
        let tool_choice = tool_choice
            .map(|v| crate::py_values::value_from_py(v.as_any(), "tool_choice"))
            .transpose()?;
        let extra_kwargs = extra_kwargs
            .map(|v| match crate::py_values::value_from_py(v.as_any(), "extra_kwargs")? {
                ::serde_json::Value::Object(map) => Ok(map),
                _ => Err(::pyo3::exceptions::PyTypeError::new_err(concat!(
                    "extra_kwargs",
                    ": expected a dict"
                ))),
            })
            .transpose()?;
        let conn_options = conn_options
            .map(|v| crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
            .transpose()?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let out = <FallbackLlmImpl as ::lk_agents_abi::llm::fallback::FallbackLlm>::chat(&this, cx, chat_ctx, tools, parallel_tool_calls, tool_choice, extra_kwargs, conn_options)
                .await.map_err(|e: ::lk_agents_abi::errors::ProviderError| <::lk_agents_abi::errors::ProviderError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    FallbackLlmChunks(::lk_agents_runtime::net::source::SharedStream::new(
                        ::std::boxed::Box::new(out),
                        ::lk_agents_runtime::process::host_clock(),
                    )),
                    py,
                )
            })
        })
    }
}

impl FallbackLlm {
    /// The implementation its `__init__` built.
    pub(crate) fn engine(&self) -> PyResult<&::std::sync::Arc<FallbackLlmImpl>> {
        self.0.get().ok_or_else(|| crate::py_objects::unbuilt("FallbackLlm"))
    }
}

// Wherever the host passes a `::lk_agents_abi::Llm`, an instance of this class is itself once built.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::Llm>(),
        read: |obj| match obj.cast::<FallbackLlm>() {
            Ok(this) => {
                let engine = this.get().0.get().cloned().map(|engine| -> ::std::sync::Arc<dyn ::lk_agents_abi::Llm> { engine });
                crate::py_objects::built(obj, engine, "FallbackLlm")
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

/// One stream of `::lk_agents_abi::LlmChunk` items: `recv()` resolves to the next, `None` at the end.
#[pyclass(frozen, name = "FallbackLlmChunks", module = "livekit.agents._core")]
pub struct FallbackLlmChunks(
    ::lk_agents_runtime::net::source::SharedStream<::lk_agents_abi::LlmChunk>,
);

#[pymethods]
impl FallbackLlmChunks {
    fn recv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        crate::py_streams::recv_native(&self.0, py, |py, item| {
            Ok(crate::generated::records::llm::chat_chunk_to_py(py, item)?.unbind())
        })
    }

    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        crate::py_streams::close_native(&self.0, py)
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/fallback.rs.
type FallbackTtsImpl =
    <crate::generated::implementations::Selected as super::Implementations>::FallbackTts;

fn _extract_fallback_tts_new_max_retry_per_tts(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackTtsNewMaxRetryPerTtsInput> {
    crate::py_values::number_from_py::<u32>(obj.as_any(), "max_retry_per_tts")
}
type FallbackTtsNewMaxRetryPerTtsInput = u32;

fn _extract_fallback_tts_new_attempt_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackTtsNewAttemptTimeoutInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "attempt_timeout")).map(Some)
    }
}
type FallbackTtsNewAttemptTimeoutInput = ::std::option::Option<f64>;

fn _extract_fallback_tts_new_sample_rate(
    obj: &Bound<'_, PyAny>,
) -> PyResult<FallbackTtsNewSampleRateInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<u32>(obj.as_any(), "sample_rate")).map(Some)
    }
}
type FallbackTtsNewSampleRateInput = ::std::option::Option<u32>;

/// `tts.FallbackAdapter`'s engine as the host builds it; the public class stays Python.
#[pyclass(frozen, weakref, subclass, name = "FallbackTts", module = "livekit.agents._core")]
pub struct FallbackTts(pub(crate) ::std::sync::OnceLock<::std::sync::Arc<FallbackTtsImpl>>);

#[pymethods]
impl FallbackTts {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, ::pyo3::types::PyTuple>,
        _kwargs: Option<&Bound<'_, ::pyo3::types::PyDict>>,
    ) -> Self {
        Self(::std::sync::OnceLock::new())
    }

    /// `tts` in order; `sample_rate` defaults to the highest of theirs, the others resampled.
    /// `observer` hears the chain's availability and failures.
    #[pyo3(signature = (tts, *, max_retry_per_tts = 2, attempt_timeout = None, sample_rate = None))]
    fn __init__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        tts: Bound<'_, PyAny>,
        #[pyo3(from_py_with = _extract_fallback_tts_new_max_retry_per_tts)]
        max_retry_per_tts: FallbackTtsNewMaxRetryPerTtsInput,
        #[pyo3(from_py_with = _extract_fallback_tts_new_attempt_timeout)]
        attempt_timeout: FallbackTtsNewAttemptTimeoutInput,
        #[pyo3(from_py_with = _extract_fallback_tts_new_sample_rate)]
        sample_rate: FallbackTtsNewSampleRateInput,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let once = || ::pyo3::exceptions::PyRuntimeError::new_err("FallbackTts.__init__ runs once");
        if slf.get().0.get().is_some() {
            return Err(once());
        }
        let env = crate::process::env();
        let label = crate::py_objects::class_label(slf.as_any())?;
        let observer = crate::generated::llm::ChainObserverProxy::weak(slf.as_any())?;
        let tts = tts.try_iter().and_then(|items| {
            items
                .map(|item| {
                    let item = item?;
                    crate::generated::tts::TtsProxy::from_host(item.as_any())
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let out = crate::py_calls::detached(py, || {
            <FallbackTtsImpl as ::lk_agents_abi::llm::fallback::FallbackTts>::new(
                &env,
                label,
                observer,
                tts,
                max_retry_per_tts,
                attempt_timeout,
                sample_rate,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::Invalid| {
            <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        slf.get().0.set(::std::sync::Arc::new(out)).map_err(|_| once())
    }

    /// Warm the first member with the options used for an attempt.
    fn prewarm(&self, py: Python<'_>) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let cx = crate::py_calls::entry_cx()?;
        crate::py_calls::detach_in_entry(py, || {
            <FallbackTtsImpl as ::lk_agents_abi::llm::fallback::FallbackTts>::prewarm(engine, cx)
        });
        Ok(())
    }

    /// Which entry most recently served, as a position in the host's list.
    #[getter]
    #[pyo3(name = "_core_active_index")]
    fn active_index(&self, py: Python<'_>) -> PyResult<usize> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <FallbackTtsImpl as ::lk_agents_abi::llm::fallback::FallbackTts>::active_index(engine)
        });
        ::pyo3::PyResult::Ok(out)
    }

    #[getter]
    fn capabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <FallbackTtsImpl as ::lk_agents_abi::llm::fallback::FallbackTts>::capabilities(engine)
        });
        crate::generated::records::tts::tts_capabilities_to_py(py, out)
    }

    #[getter]
    fn sample_rate(&self, py: Python<'_>) -> PyResult<u32> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <FallbackTtsImpl as ::lk_agents_abi::llm::fallback::FallbackTts>::sample_rate(engine)
        });
        ::pyo3::PyResult::Ok(out)
    }

    #[getter]
    fn num_channels(&self, py: Python<'_>) -> PyResult<u16> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <FallbackTtsImpl as ::lk_agents_abi::llm::fallback::FallbackTts>::num_channels(engine)
        });
        ::pyo3::PyResult::Ok(out)
    }

    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let () =
                <FallbackTtsImpl as ::lk_agents_abi::llm::fallback::FallbackTts>::aclose(&this)
                    .await;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }
}

impl FallbackTts {
    /// The implementation its `__init__` built.
    pub(crate) fn engine(&self) -> PyResult<&::std::sync::Arc<FallbackTtsImpl>> {
        self.0.get().ok_or_else(|| crate::py_objects::unbuilt("FallbackTts"))
    }
}

// Wherever the host passes a `::lk_agents_abi::Tts`, an instance of this class is itself once built.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::Tts>(),
        read: |obj| match obj.cast::<FallbackTts>() {
            Ok(this) => {
                let engine = this.get().0.get().cloned().map(|engine| -> ::std::sync::Arc<dyn ::lk_agents_abi::Tts> { engine });
                crate::py_objects::built(obj, engine, "FallbackTts")
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/fallback.rs.
type RealtimeFallbackModelImpl =
    <crate::generated::implementations::Selected as super::Implementations>::RealtimeFallbackModel;

fn _extract_realtime_fallback_model_new_cooldown(
    obj: &Bound<'_, PyAny>,
) -> PyResult<RealtimeFallbackModelNewCooldownInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "cooldown")
}
type RealtimeFallbackModelNewCooldownInput = f64;

fn _extract_realtime_fallback_model_new_attempt_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<RealtimeFallbackModelNewAttemptTimeoutInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "attempt_timeout")).map(Some)
    }
}
type RealtimeFallbackModelNewAttemptTimeoutInput = ::std::option::Option<f64>;

/// `llm.RealtimeModelFallbackAdapter`'s engine: the generated facade holds native resources; host
/// provider objects use the shared bridge.
#[pyclass(
    frozen,
    weakref,
    subclass,
    name = "RealtimeFallbackModel",
    module = "livekit.agents._core"
)]
pub struct RealtimeFallbackModel(
    pub(crate) ::std::sync::OnceLock<::std::sync::Arc<RealtimeFallbackModelImpl>>,
);

#[pymethods]
impl RealtimeFallbackModel {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, ::pyo3::types::PyTuple>,
        _kwargs: Option<&Bound<'_, ::pyo3::types::PyDict>>,
    ) -> Self {
        Self(::std::sync::OnceLock::new())
    }

    /// `models` in order; `observer` hears the chain's availability and failures.
    #[pyo3(signature = (models, *, cooldown = 10.0, attempt_timeout = None, regenerate_on_swap = true))]
    fn __init__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        models: Bound<'_, PyAny>,
        #[pyo3(from_py_with = _extract_realtime_fallback_model_new_cooldown)]
        cooldown: RealtimeFallbackModelNewCooldownInput,
        #[pyo3(from_py_with = _extract_realtime_fallback_model_new_attempt_timeout)]
        attempt_timeout: RealtimeFallbackModelNewAttemptTimeoutInput,
        regenerate_on_swap: bool,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let once = || {
            ::pyo3::exceptions::PyRuntimeError::new_err("RealtimeFallbackModel.__init__ runs once")
        };
        if slf.get().0.get().is_some() {
            return Err(once());
        }
        let env = crate::process::env();
        let label = crate::py_objects::class_label(slf.as_any())?;
        let observer = crate::generated::llm::ChainObserverProxy::weak(slf.as_any())?;
        let models = models.try_iter().and_then(|items| {
            items
                .map(|item| {
                    let item = item?;
                    crate::generated::records::llm_fallback::realtime_leg_from_py(item.as_any())
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let out = crate::py_calls::detached(py, || <RealtimeFallbackModelImpl as ::lk_agents_abi::llm::fallback::RealtimeFallbackModel>::new(&env, label, observer, models, cooldown, attempt_timeout, regenerate_on_swap)).map_err(|e: ::lk_agents_abi::llm::realtime::RealtimeConfigurationError| <::lk_agents_abi::llm::realtime::RealtimeConfigurationError as crate::py_errors::HostException>::to_py_err(&e))?;
        slf.get().0.set(::std::sync::Arc::new(out)).map_err(|_| once())
    }

    /// Which entry most recently served, as a position in the host's list.
    #[getter]
    #[pyo3(name = "_core_active_index")]
    fn active_index(&self, py: Python<'_>) -> PyResult<usize> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <RealtimeFallbackModelImpl as ::lk_agents_abi::llm::fallback::RealtimeFallbackModel>::active_index(engine)
        });
        ::pyo3::PyResult::Ok(out)
    }

    /// The members' capabilities, merged: the pipeline-shaping ones agree, the others are ANDed.
    #[getter]
    fn capabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <RealtimeFallbackModelImpl as ::lk_agents_abi::llm::fallback::RealtimeFallbackModel>::capabilities(engine)
        });
        crate::generated::records::realtime::realtime_capabilities_to_py(py, out)
    }

    #[pyo3(name = "_core_restart")]
    #[pyo3(signature = (*, switch_model = false))]
    fn restart<'py>(&self, py: Python<'py>, switch_model: bool) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let this = ::std::sync::Arc::clone(engine);
        crate::py_calls::future_into_py(py, async move {
            let () = <RealtimeFallbackModelImpl as ::lk_agents_abi::llm::fallback::RealtimeFallbackModel>::restart(&this, switch_model)
                .await;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }
}

impl RealtimeFallbackModel {
    /// The implementation its `__init__` built.
    pub(crate) fn engine(&self) -> PyResult<&::std::sync::Arc<RealtimeFallbackModelImpl>> {
        self.0.get().ok_or_else(|| crate::py_objects::unbuilt("RealtimeFallbackModel"))
    }
}

// Wherever the host passes a `::lk_agents_abi::Realtime`, an instance of this class is itself once built.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::Realtime>(),
        read: |obj| match obj.cast::<RealtimeFallbackModel>() {
            Ok(this) => {
                let engine = this.get().0.get().cloned().map(|engine| -> ::std::sync::Arc<dyn ::lk_agents_abi::Realtime> { engine });
                crate::py_objects::built(obj, engine, "RealtimeFallbackModel")
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/inference.rs.
type InferenceLlmImpl =
    <crate::generated::implementations::Selected as super::Implementations>::InferenceLlm;
type InferenceLlmInferenceClassOutput = ::std::option::Option<::std::string::String>;

/// The gateway LLM behind `inference.LLM`. One instance serves every job it is handed to; each
/// request carries the identity of the job it runs for.
#[pyclass(frozen, weakref, subclass, name = "InferenceLlm", module = "livekit.agents._core")]
pub struct InferenceLlm(pub(crate) ::std::sync::OnceLock<::std::sync::Arc<InferenceLlmImpl>>);

#[pymethods]
impl InferenceLlm {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, ::pyo3::types::PyTuple>,
        _kwargs: Option<&Bound<'_, ::pyo3::types::PyDict>>,
    ) -> Self {
        Self(::std::sync::OnceLock::new())
    }

    /// A client of `model`. Starts nothing. On the LiveKit Inference gateway by default, its
    /// URL and key pair resolved from the given values, the environment and the server's
    /// settings; with `endpoint`, an OpenAI-compatible provider called with its own key and no
    /// LiveKit header.
    #[pyo3(signature = (model, *, provider = None, base_url = None, api_key = None, api_secret = None, inference_class = None, extra_kwargs = None, endpoint = None, conn_options = None))]
    fn __init__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        model: ::std::string::String,
        provider: ::std::option::Option<::std::string::String>,
        base_url: ::std::option::Option<::std::string::String>,
        api_key: ::std::option::Option<::std::string::String>,
        api_secret: ::std::option::Option<::std::string::String>,
        inference_class: ::std::option::Option<::std::string::String>,
        extra_kwargs: Option<Bound<'_, PyAny>>,
        endpoint: Option<Bound<'_, PyAny>>,
        conn_options: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let once =
            || ::pyo3::exceptions::PyRuntimeError::new_err("InferenceLlm.__init__ runs once");
        if slf.get().0.get().is_some() {
            return Err(once());
        }
        let env = crate::process::env();
        let label = crate::py_objects::class_label(slf.as_any())?;
        let events = crate::generated::types::ProviderEventsProxy::weak(slf.as_any())?;
        let extra_kwargs = extra_kwargs
            .map(|v| match crate::py_values::value_from_py(v.as_any(), "extra_kwargs")? {
                ::serde_json::Value::Object(map) => Ok(map),
                _ => Err(::pyo3::exceptions::PyTypeError::new_err(concat!(
                    "extra_kwargs",
                    ": expected a dict"
                ))),
            })
            .transpose()?;
        let endpoint = endpoint
            .map(|v| {
                crate::generated::records::llm_provider_options::provider_endpoint_from_py(
                    v.as_any(),
                )
            })
            .transpose()?;
        let conn_options = conn_options
            .map(|v| crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
            .transpose()?;
        let out = crate::py_calls::detached(py, || {
            <InferenceLlmImpl as ::lk_agents_abi::llm::inference::InferenceLlm>::new(
                &env,
                label,
                events,
                model,
                provider,
                base_url,
                api_key,
                api_secret,
                inference_class,
                extra_kwargs,
                endpoint,
                conn_options,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::Invalid| {
            <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        slf.get().0.set(::std::sync::Arc::new(out)).map_err(|_| once())
    }

    #[getter]
    fn model(&self, py: Python<'_>) -> PyResult<::std::string::String> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <InferenceLlmImpl as ::lk_agents_abi::llm::inference::InferenceLlm>::model(engine)
        });
        ::pyo3::PyResult::Ok(out)
    }

    /// The persistent request options, a copy.
    #[getter]
    #[pyo3(name = "_core_extra_kwargs")]
    fn extra_kwargs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <InferenceLlmImpl as ::lk_agents_abi::llm::inference::InferenceLlm>::extra_kwargs(
                engine,
            )
        });
        ::pyo3::PyResult::Ok(crate::py_values::extra_to_py(py, &out)?.into_any())
    }

    /// The scheduling class of its requests.
    #[getter]
    #[pyo3(name = "_core_inference_class")]
    fn inference_class(&self, py: Python<'_>) -> PyResult<InferenceLlmInferenceClassOutput> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <InferenceLlmImpl as ::lk_agents_abi::llm::inference::InferenceLlm>::inference_class(
                engine,
            )
        });
        ::pyo3::PyResult::Ok(out)
    }

    /// The policy this client was given, which a session or run that supplies none keeps.
    #[pyo3(name = "_core_conn_options")]
    fn conn_options<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <InferenceLlmImpl as ::lk_agents_abi::llm::inference::InferenceLlm>::conn_options(
                engine,
            )
        });
        crate::generated::records::connect::api_connect_options_to_py(py, out)
    }

    /// Read by the next ``chat()``. ``extra_kwargs`` replaces the persistent kwargs, and
    /// ``endpoint`` the provider endpoint.
    #[pyo3(name = "_core_update_options")]
    #[pyo3(signature = (*, model = None, extra_kwargs = None, endpoint = None))]
    fn update_options(
        &self,
        py: Python<'_>,
        model: ::std::option::Option<::std::string::String>,
        extra_kwargs: Option<Bound<'_, PyAny>>,
        endpoint: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let extra_kwargs = extra_kwargs
            .map(|v| match crate::py_values::value_from_py(v.as_any(), "extra_kwargs")? {
                ::serde_json::Value::Object(map) => Ok(map),
                _ => Err(::pyo3::exceptions::PyTypeError::new_err(concat!(
                    "extra_kwargs",
                    ": expected a dict"
                ))),
            })
            .transpose()?;
        let endpoint = endpoint
            .map(|v| {
                crate::generated::records::llm_provider_options::provider_endpoint_from_py(
                    v.as_any(),
                )
            })
            .transpose()?;
        crate::py_calls::detached(py, || {
            <InferenceLlmImpl as ::lk_agents_abi::llm::inference::InferenceLlm>::update_options(
                engine,
                model,
                extra_kwargs,
                endpoint,
            )
        });
        Ok(())
    }

    /// Opens a completion of `chat_ctx`; no I/O until the first pull. Its requests carry the
    /// identity of the job `cx` runs for and `inference_class`, else the client's class.
    #[pyo3(name = "_core_native_chat")]
    #[pyo3(signature = (*, chat_ctx, tools = None, conn_options = None, parallel_tool_calls = None, tool_choice = None, response_format = None, inference_class = None, extra_kwargs = None))]
    fn chat(
        &self,
        py: Python<'_>,
        chat_ctx: Bound<'_, PyAny>,
        tools: Option<Bound<'_, PyAny>>,
        conn_options: Option<Bound<'_, PyAny>>,
        parallel_tool_calls: ::std::option::Option<bool>,
        tool_choice: Option<Bound<'_, PyAny>>,
        response_format: Option<Bound<'_, PyAny>>,
        inference_class: ::std::option::Option<::std::string::String>,
        extra_kwargs: Option<Bound<'_, PyAny>>,
    ) -> PyResult<InferenceLlmChunks> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let cx = crate::py_calls::entry_cx()?;
        let chat_ctx =
            crate::generated::records::llm_fallback::host_chat_context_from_py(chat_ctx.as_any())?;
        let tools = tools
            .map(|v| crate::generated::records::llm_fallback::host_tools_from_py(v.as_any()))
            .transpose()?;
        let conn_options = conn_options
            .map(|v| crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
            .transpose()?;
        let tool_choice = tool_choice
            .map(|v| {
                crate::generated::records::from_representation::<
                    ::lk_agents_abi::ToolChoice,
                    ::serde_json::Value,
                >(crate::py_values::value_from_py(v.as_any(), "tool_choice")?)
            })
            .transpose()?;
        let response_format = response_format
            .map(|v| {
                crate::generated::records::llm_provider_options::response_format_from_py(v.as_any())
            })
            .transpose()?;
        let extra_kwargs = extra_kwargs
            .map(|v| match crate::py_values::value_from_py(v.as_any(), "extra_kwargs")? {
                ::serde_json::Value::Object(map) => Ok(map),
                _ => Err(::pyo3::exceptions::PyTypeError::new_err(concat!(
                    "extra_kwargs",
                    ": expected a dict"
                ))),
            })
            .transpose()?;
        let out = crate::py_calls::detached(py, || {
            <InferenceLlmImpl as ::lk_agents_abi::llm::inference::InferenceLlm>::chat(
                engine,
                cx,
                chat_ctx,
                tools,
                conn_options,
                parallel_tool_calls,
                tool_choice,
                response_format,
                inference_class,
                extra_kwargs,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::ApiError| {
            <::lk_agents_abi::errors::ApiError as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        ::pyo3::PyResult::Ok(InferenceLlmChunks(
            ::lk_agents_runtime::net::source::SharedStream::new(
                ::std::boxed::Box::new(out),
                ::lk_agents_runtime::process::host_clock(),
            ),
        ))
    }
}

impl InferenceLlm {
    /// The implementation its `__init__` built.
    pub(crate) fn engine(&self) -> PyResult<&::std::sync::Arc<InferenceLlmImpl>> {
        self.0.get().ok_or_else(|| crate::py_objects::unbuilt("InferenceLlm"))
    }
}

// Wherever the host passes a `::lk_agents_abi::Llm`, an instance of this class is itself once built.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::Llm>(),
        read: |obj| match obj.cast::<InferenceLlm>() {
            Ok(this) => {
                let engine = this.get().0.get().cloned().map(|engine| -> ::std::sync::Arc<dyn ::lk_agents_abi::Llm> { engine });
                crate::py_objects::built(obj, engine, "InferenceLlm")
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

/// One stream of `::lk_agents_abi::LlmChunk` items: `recv()` resolves to the next, `None` at the end.
#[pyclass(frozen, name = "InferenceLlmChunks", module = "livekit.agents._core")]
pub struct InferenceLlmChunks(
    ::lk_agents_runtime::net::source::SharedStream<::lk_agents_abi::LlmChunk>,
);

#[pymethods]
impl InferenceLlmChunks {
    fn recv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        crate::py_streams::recv_native(&self.0, py, |py, item| {
            Ok(crate::generated::records::llm::chat_chunk_to_py(py, item)?.unbind())
        })
    }

    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        crate::py_streams::close_native(&self.0, py)
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/inference.rs.
type LlmChoiceParserImpl =
    <crate::generated::implementations::Selected as super::Implementations>::ChoiceParser;

/// Accumulates the streamed choices of one OpenAI-compatible completion into chunks:
/// `inference.LLMStream` over a plugin's own client. The model's own syntax (reasoning, template
/// tokens) is taken out above every provider, not here.
#[pyclass(name = "LlmChoiceParser", module = "livekit.agents._core")]
pub struct LlmChoiceParser(pub(crate) LlmChoiceParserImpl);

#[pymethods]
impl LlmChoiceParser {
    #[new]
    fn new(py: Python<'_>) -> PyResult<LlmChoiceParser> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(
            py,
            <LlmChoiceParserImpl as ::lk_agents_abi::llm::inference::ChoiceParser>::new,
        );
        ::pyo3::PyResult::Ok(LlmChoiceParser(out))
    }

    /// The chunk `choice` (one streamed choice of completion `id`) completes, if any.
    #[pyo3(signature = (id, choice))]
    fn parse<'py>(
        &mut self,
        py: Python<'py>,
        id: ::std::string::String,
        choice: Bound<'_, PyAny>,
    ) -> PyResult<::std::option::Option<Bound<'py, PyAny>>> {
        crate::py_calls::check_pid()?;
        let choice = crate::py_values::value_from_py(choice.as_any(), "choice")?;
        let out = <LlmChoiceParserImpl as ::lk_agents_abi::llm::inference::ChoiceParser>::parse(
            &mut self.0,
            id,
            choice,
        )
        .map_err(|e: ::lk_agents_abi::errors::Invalid| {
            <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        out.map(|value| crate::generated::records::llm::chat_chunk_to_py(py, value)).transpose()
    }

    /// The stream ended: the chunk closing a call no `finish_reason` closed.
    fn finish<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<::std::option::Option<Bound<'py, PyAny>>> {
        crate::py_calls::check_pid()?;
        let out = <LlmChoiceParserImpl as ::lk_agents_abi::llm::inference::ChoiceParser>::finish(
            &mut self.0,
        );
        out.map(|value| crate::generated::records::llm::chat_chunk_to_py(py, value)).transpose()
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/inference.rs.
type CompletionWireImpl =
    <crate::generated::implementations::Selected as super::Implementations>::CompletionWire;

/// The usage chunk of a streamed completion chunk, when it reports usage.
#[pyfunction]
#[pyo3(signature = (chunk))]
pub fn llm_usage_chunk<'py>(
    py: Python<'py>,
    chunk: Bound<'_, PyAny>,
) -> PyResult<::std::option::Option<Bound<'py, PyAny>>> {
    crate::py_calls::check_pid()?;
    let chunk = crate::py_values::value_from_py(chunk.as_any(), "chunk")?;
    let out = crate::py_calls::detached(py, || {
        <CompletionWireImpl as ::lk_agents_abi::llm::inference::CompletionWire>::llm_usage_chunk(
            chunk,
        )
    })
    .map_err(|e: ::lk_agents_abi::errors::Invalid| {
        <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e)
    })?;
    out.map(|value| crate::generated::records::llm::chat_chunk_to_py(py, value)).transpose()
}

// Declared in rust/crates/lk-agents-abi/src/llm/mcp.rs.
type McpSessionImpl =
    <crate::generated::implementations::Selected as super::Implementations>::McpSession;

fn _extract_mcp_session_new_init_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<McpSessionNewInitTimeoutInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "init_timeout")
}
type McpSessionNewInitTimeoutInput = f64;

fn _extract_mcp_session_new_request_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<McpSessionNewRequestTimeoutInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "request_timeout")).map(Some)
    }
}
type McpSessionNewRequestTimeoutInput = ::std::option::Option<f64>;

fn _extract_mcp_session_new_read_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<McpSessionNewReadTimeoutInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "read_timeout")).map(Some)
    }
}
type McpSessionNewReadTimeoutInput = ::std::option::Option<f64>;

fn _extract_mcp_session_call_tool_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<McpSessionCallToolTimeoutInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<f64>(obj.as_any(), "timeout")).map(Some)
    }
}
type McpSessionCallToolTimeoutInput = ::std::option::Option<f64>;

/// An SDK session whose owner cancels and joins independently of request borrowers.
#[pyclass(frozen, name = "McpSession", module = "livekit.agents._core")]
pub struct McpSession(pub(crate) ::std::sync::Arc<McpSessionImpl>);

#[pymethods]
impl McpSession {
    /// `init_timeout` bounds connecting, the handshake and a listing; `request_timeout` one
    /// request without a reply or progress, `None` for no limit; `read_timeout` an idle HTTP
    /// reply stream.
    #[new]
    #[pyo3(signature = (init_timeout, request_timeout, read_timeout = None))]
    fn new(
        py: Python<'_>,
        #[pyo3(from_py_with = _extract_mcp_session_new_init_timeout)]
        init_timeout: McpSessionNewInitTimeoutInput,
        #[pyo3(from_py_with = _extract_mcp_session_new_request_timeout)]
        request_timeout: McpSessionNewRequestTimeoutInput,
        #[pyo3(from_py_with = _extract_mcp_session_new_read_timeout)]
        read_timeout: McpSessionNewReadTimeoutInput,
    ) -> PyResult<McpSession> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let out = crate::py_calls::detached(py, || {
            <McpSessionImpl as ::lk_agents_abi::llm::mcp::McpSession>::new(
                &env,
                init_timeout,
                request_timeout,
                read_timeout,
            )
        })
        .map_err(|e: ::lk_agents_abi::llm::mcp::McpError| {
            <::lk_agents_abi::llm::mcp::McpError as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        ::pyo3::PyResult::Ok(McpSession(::std::sync::Arc::new(out)))
    }

    #[getter]
    fn connected(&self, py: Python<'_>) -> PyResult<bool> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <McpSessionImpl as ::lk_agents_abi::llm::mcp::McpSession>::connected(&self.0)
        });
        ::pyo3::PyResult::Ok(out)
    }

    /// Seconds until a failed session may reconnect; zero when it may now.
    #[getter]
    fn retry_in(&self, py: Python<'_>) -> PyResult<f64> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <McpSessionImpl as ::lk_agents_abi::llm::mcp::McpSession>::retry_in(&self.0)
        });
        ::pyo3::PyResult::Ok(out)
    }

    #[pyo3(signature = (url, headers, auth))]
    fn connect_http<'py>(
        &self,
        py: Python<'py>,
        url: ::std::string::String,
        headers: ::std::collections::BTreeMap<::std::string::String, ::std::string::String>,
        auth: ::std::option::Option<::std::string::String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let () = <McpSessionImpl as ::lk_agents_abi::llm::mcp::McpSession>::connect_http(
                &this, &env, url, headers, auth,
            )
            .await
            .map_err(|e: ::lk_agents_abi::llm::mcp::McpError| {
                <::lk_agents_abi::llm::mcp::McpError as crate::py_errors::HostException>::to_py_err(
                    &e,
                )
            })?;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }

    #[pyo3(signature = (command, args, env = None, cwd = None))]
    fn connect_stdio<'py>(
        &self,
        py: Python<'py>,
        command: ::std::string::String,
        args: ::std::vec::Vec<::std::string::String>,
        env: ::std::option::Option<
            ::std::collections::BTreeMap<::std::string::String, ::std::string::String>,
        >,
        cwd: ::std::option::Option<::std::string::String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let () = <McpSessionImpl as ::lk_agents_abi::llm::mcp::McpSession>::connect_stdio(
                &this, command, args, env, cwd,
            )
            .await
            .map_err(|e: ::lk_agents_abi::llm::mcp::McpError| {
                <::lk_agents_abi::llm::mcp::McpError as crate::py_errors::HostException>::to_py_err(
                    &e,
                )
            })?;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }

    fn list_tools<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let out = <McpSessionImpl as ::lk_agents_abi::llm::mcp::McpSession>::list_tools(&this, )
                .await.map_err(|e: ::lk_agents_abi::llm::mcp::McpError| <::lk_agents_abi::llm::mcp::McpError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    ::pyo3::types::PyList::new(
                        py,
                        out.into_iter()
                            .map(|x| crate::generated::records::mcp::mcp_tool_to_py(py, x))
                            .collect::<PyResult<Vec<_>>>()?,
                    )?
                    .into_any(),
                    py,
                )
            })
        })
    }

    #[pyo3(signature = (name, arguments, timeout, progress, host_context))]
    fn call_tool<'py>(
        &self,
        py: Python<'py>,
        name: ::std::string::String,
        arguments: Bound<'_, PyAny>,
        #[pyo3(from_py_with = _extract_mcp_session_call_tool_timeout)]
        timeout: McpSessionCallToolTimeoutInput,
        progress: Option<Bound<'_, PyAny>>,
        host_context: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let arguments =
            crate::generated::records::from_representation::<
                ::lk_agents_abi::llm::mcp::JsonObject,
                ::serde_json::Value,
            >(crate::py_values::value_from_py(arguments.as_any(), "arguments")?)?;
        let progress = progress
            .map(|v| crate::generated::llm::McpProgressProxy::from_host(v.as_any()))
            .transpose()?;
        let host_context =
            host_context.map(|v| crate::py_objects::object_ref_from_py(v.as_any())).transpose()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let out = <McpSessionImpl as ::lk_agents_abi::llm::mcp::McpSession>::call_tool(
                &this,
                name,
                arguments,
                timeout,
                progress,
                host_context,
            )
            .await
            .map_err(|e: ::lk_agents_abi::llm::mcp::McpError| {
                <::lk_agents_abi::llm::mcp::McpError as crate::py_errors::HostException>::to_py_err(
                    &e,
                )
            })?;
            Python::attach(|py| {
                ::pyo3::IntoPyObjectExt::into_py_any(
                    crate::generated::records::mcp::call_tool_result_to_py(py, out)?,
                    py,
                )
            })
        })
    }

    fn close<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let () = <McpSessionImpl as ::lk_agents_abi::llm::mcp::McpSession>::close(&this).await;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/mcp.rs.
type CoreMcpToolsetLifecycleImpl =
    <crate::generated::implementations::Selected as super::Implementations>::McpToolsetLifecycle;

fn _extract_mcp_toolset_lifecycle_new_idle_timeout(
    obj: &Bound<'_, PyAny>,
) -> PyResult<McpToolsetLifecycleNewIdleTimeoutInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "idle_timeout")
}
type McpToolsetLifecycleNewIdleTimeoutInput = f64;

/// An `MCPToolset`'s lifecycle: one listing at a time; an
/// unreachable server leaves the toolset without tools and is listed again in the background at
/// the session's backoff until it answers; the connection closes `idle_timeout` seconds after the
/// last run released the toolset unless a run sets it up again first. `host` is the toolset,
/// held only while a recovery or an idle close is pending; both end when the lifecycle drops.
#[pyclass(frozen, name = "_core_McpToolsetLifecycle", module = "livekit.agents._core")]
pub struct CoreMcpToolsetLifecycle(pub(crate) ::std::sync::Arc<CoreMcpToolsetLifecycleImpl>);

#[pymethods]
impl CoreMcpToolsetLifecycle {
    /// `server` names the server in logs; `session` owns the reconnect backoff; `idle_timeout`
    /// is the seconds an unused connection stays open ([`MCP_IDLE_CLOSE_SECONDS`] by default).
    #[new]
    #[pyo3(signature = (server, session, idle_timeout))]
    fn new(
        py: Python<'_>,
        server: ::std::string::String,
        session: Bound<'_, PyAny>,
        #[pyo3(from_py_with = _extract_mcp_toolset_lifecycle_new_idle_timeout)]
        idle_timeout: McpToolsetLifecycleNewIdleTimeoutInput,
    ) -> PyResult<CoreMcpToolsetLifecycle> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let session = session
            .cast::<super::llm::McpSession>()
            .map(|value| ::std::sync::Arc::clone(&value.get().0))
            .map_err(::pyo3::PyErr::from)?;
        let out = crate::py_calls::detached(py, || {
            <CoreMcpToolsetLifecycleImpl as ::lk_agents_abi::llm::mcp::McpToolsetLifecycle>::new(
                &env,
                server,
                session,
                idle_timeout,
            )
        })
        .map_err(|e: ::lk_agents_abi::llm::mcp::McpError| {
            <::lk_agents_abi::llm::mcp::McpError as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        ::pyo3::PyResult::Ok(CoreMcpToolsetLifecycle(::std::sync::Arc::new(out)))
    }

    /// Disarm a pending idle close, then list the tools unless they are listed or a recovery
    /// is under way. A failed listing is logged and recovered in the background; a cancelled
    /// setup cancels its listing.
    #[pyo3(signature = (host))]
    fn setup<'py>(&self, py: Python<'py>, host: Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let host = crate::generated::llm::McpToolsetHostProxy::from_host(host.as_any())?;
        let context = crate::py_calls::entered();
        let cx = crate::py_calls::entry_cx()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let () = <CoreMcpToolsetLifecycleImpl as ::lk_agents_abi::llm::mcp::McpToolsetLifecycle>::setup(&this, host, context, cx)
                .await;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }

    /// The last run released the toolset: stop a recovery (its listing cancelled and settled)
    /// and arm the idle close.
    #[pyo3(signature = (host))]
    fn release<'py>(&self, py: Python<'py>, host: Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let host = crate::generated::llm::McpToolsetHostProxy::from_host(host.as_any())?;
        let context = crate::py_calls::entered();
        let cx = crate::py_calls::entry_cx()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let () = <CoreMcpToolsetLifecycleImpl as ::lk_agents_abi::llm::mcp::McpToolsetLifecycle>::release(&this, host, context, cx)
                .await;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/mcp.rs.
type McpToolsImpl =
    <crate::generated::implementations::Selected as super::Implementations>::McpTools;

#[pyfunction]
#[pyo3(signature = (config))]
pub fn resolve_mcp_tool_options<'py>(
    py: Python<'py>,
    config: Option<Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::check_pid()?;
    let config = config
        .map(|v| crate::generated::records::mcp::mcp_tool_options_from_py(v.as_any()))
        .transpose()?;
    let out = crate::py_calls::detached(py, || {
        <McpToolsImpl as ::lk_agents_abi::llm::mcp::McpTools>::resolve_tool_options(config)
    })
    .map_err(|e: ::lk_agents_abi::llm::mcp::McpError| {
        <::lk_agents_abi::llm::mcp::McpError as crate::py_errors::HostException>::to_py_err(&e)
    })?;
    crate::generated::records::mcp::resolved_tool_options_to_py(py, out)
}

/// The schema a listed tool is offered to the model as.
#[pyfunction]
#[pyo3(signature = (tool))]
pub fn mcp_raw_schema<'py>(py: Python<'py>, tool: Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::check_pid()?;
    let tool = crate::generated::records::mcp::mcp_tool_from_py(tool.as_any())?;
    let out = crate::py_calls::detached(py, || {
        <McpToolsImpl as ::lk_agents_abi::llm::mcp::McpTools>::raw_schema(tool)
    });
    ::pyo3::PyResult::Ok({
        let scalar: ::serde_json::Value = out.into();
        crate::py_values::value_to_py(py, &scalar)?
    })
}

#[pyfunction]
#[pyo3(signature = (tool_name, result))]
pub fn mcp_render_result(
    py: Python<'_>,
    tool_name: ::std::string::String,
    result: Bound<'_, PyAny>,
) -> PyResult<::std::string::String> {
    crate::py_calls::check_pid()?;
    let result = crate::generated::records::mcp::call_tool_result_from_py(result.as_any())?;
    let out = crate::py_calls::detached(py, || {
        <McpToolsImpl as ::lk_agents_abi::llm::mcp::McpTools>::render_result(tool_name, result)
    })
    .map_err(|e: ::lk_agents_abi::llm::mcp::McpError| {
        <::lk_agents_abi::llm::mcp::McpError as crate::py_errors::HostException>::to_py_err(&e)
    })?;
    ::pyo3::PyResult::Ok(out)
}

// Declared in rust/crates/lk-agents-abi/src/llm/provider_format/host.rs.
type LlmAlgorithmsImpl =
    <crate::generated::implementations::Selected as super::Implementations>::LlmAlgorithms;

fn _extract_llm_algorithms_prepare_provider_format_thought_signatures(
    obj: &Bound<'_, PyAny>,
) -> PyResult<LlmAlgorithmsPrepareProviderFormatThoughtSignaturesInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (obj.cast::<::pyo3::types::PyDict>().map_err(::pyo3::PyErr::from).and_then(|dict| {
            dict.iter()
                .map(|(key, item)| {
                    Ok((
                        key.extract::<::std::string::String>()?,
                        if item.is_instance_of::<::pyo3::types::PyBytes>()
                            || item.is_instance_of::<::pyo3::types::PyByteArray>()
                            || item.is_instance_of::<::pyo3::types::PyMemoryView>()
                        {
                            crate::py_values::owned_bytes(item.as_any(), "thought_signatures")
                        } else {
                            item.try_iter().and_then(|items| {
                                items
                                    .map(|item| {
                                        let item = item?;
                                        crate::py_values::number_from_py::<u8>(
                                            item.as_any(),
                                            "thought_signatures",
                                        )
                                    })
                                    .collect::<PyResult<Vec<_>>>()
                            })
                        }?,
                    ))
                })
                .collect::<PyResult<::std::collections::BTreeMap<_, _>>>()
        }))
        .map(Some)
    }
}
type LlmAlgorithmsPrepareProviderFormatThoughtSignaturesInput =
    ::std::option::Option<::std::collections::BTreeMap<::std::string::String, ::std::vec::Vec<u8>>>;

#[pyfunction]
#[pyo3(signature = (format, items, *, images = None, inject_dummy_user_message = true, inject_trailing_user_message = false, thought_signatures = None))]
pub fn to_provider_format<'py>(
    py: Python<'py>,
    format: Bound<'_, PyAny>,
    items: Bound<'_, PyAny>,
    images: Option<Bound<'_, PyAny>>,
    inject_dummy_user_message: bool,
    inject_trailing_user_message: bool,
    #[pyo3(from_py_with = _extract_llm_algorithms_prepare_provider_format_thought_signatures)]
    thought_signatures: LlmAlgorithmsPrepareProviderFormatThoughtSignaturesInput,
) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::check_pid()?;
    let env = crate::process::env();
    let format =
        crate::generated::records::provider_data::provider_format_from_py(format.as_any())?;
    let items = items.try_iter().and_then(|items| {
        items
            .map(|item| {
                let item = item?;
                crate::generated::records::chat_items::chat_item_from_py(item.as_any())
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let images = images
        .map(|v| {
            v.cast::<::pyo3::types::PyDict>().map_err(::pyo3::PyErr::from).and_then(|dict| {
                dict.iter()
                    .map(|(key, item)| {
                        Ok((
                            key.extract::<::std::string::String>()?,
                            crate::generated::records::llm::serialized_image_from_py(
                                item.as_any(),
                            )?,
                        ))
                    })
                    .collect::<PyResult<::std::collections::BTreeMap<_, _>>>()
            })
        })
        .transpose()?;
    crate::py_calls::future_into_py(py, async move {
        let out = <LlmAlgorithmsImpl as ::lk_agents_abi::llm::provider_format::host::LlmAlgorithms>::prepare_provider_format(&env, format, items, images, inject_dummy_user_message, inject_trailing_user_message, thought_signatures).await.map_err(|e: ::lk_agents_abi::errors::Invalid| <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e))?;
        Python::attach(|py| {
            ::pyo3::IntoPyObjectExt::into_py_any(
                crate::generated::records::provider_format::provider_messages_to_py(py, out)?,
                py,
            )
        })
    })
}

#[pyfunction]
#[pyo3(signature = (items, *, role, template))]
pub fn convert_mid_conversation_instructions<'py>(
    py: Python<'py>,
    items: Bound<'_, PyAny>,
    role: Bound<'_, PyAny>,
    template: ::std::string::String,
) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::check_pid()?;
    let items = items.try_iter().and_then(|items| {
        items
            .map(|item| {
                let item = item?;
                crate::generated::records::chat_items::chat_item_from_py(item.as_any())
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let role = crate::generated::records::chat_items::chat_role_from_py(role.as_any())?;
    let out = crate::py_calls::detached(py, || {
        <LlmAlgorithmsImpl as ::lk_agents_abi::llm::provider_format::host::LlmAlgorithms>::convert_mid_conversation_instructions(items, role, &template)
    });
    ::pyo3::PyResult::Ok(
        ::pyo3::types::PyList::new(
            py,
            out.into_iter()
                .map(|x| crate::generated::records::provider_format::converted_item_to_py(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any(),
    )
}

#[pyfunction]
#[pyo3(signature = (format, tools, *, tool_behavior = None, use_parameters_json_schema = false))]
pub fn to_fnc_ctx<'py>(
    py: Python<'py>,
    format: Bound<'_, PyAny>,
    tools: Bound<'_, PyAny>,
    tool_behavior: Option<Bound<'_, PyAny>>,
    use_parameters_json_schema: bool,
) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::check_pid()?;
    let format =
        crate::generated::records::provider_data::provider_format_from_py(format.as_any())?;
    let tools = tools.try_iter().and_then(|items| {
        items
            .map(|item| {
                let item = item?;
                crate::generated::records::provider_data::tool_schema_from_py(item.as_any())
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let tool_behavior = tool_behavior
        .map(|v| crate::generated::records::provider_data::tool_behavior_from_py(v.as_any()))
        .transpose()?;
    let out = crate::py_calls::detached(py, || <LlmAlgorithmsImpl as ::lk_agents_abi::llm::provider_format::host::LlmAlgorithms>::to_fnc_ctx(format, tools, tool_behavior, use_parameters_json_schema)).map_err(|e: ::lk_agents_abi::errors::Invalid| <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e))?;
    ::pyo3::PyResult::Ok(
        ::pyo3::types::PyList::new(
            py,
            out.into_iter()
                .map(|x| crate::py_values::value_to_py(py, &x))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any(),
    )
}

#[pyfunction]
#[pyo3(signature = (schema, *, null_sentinel_for_defaults = false))]
pub fn to_strict_json_schema<'py>(
    py: Python<'py>,
    schema: Bound<'_, PyAny>,
    null_sentinel_for_defaults: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let schema = crate::py_values::value_from_py(schema.as_any(), "schema")?;
    let out = crate::py_calls::detached(py, || <LlmAlgorithmsImpl as ::lk_agents_abi::llm::provider_format::host::LlmAlgorithms>::to_strict_json_schema(&schema, null_sentinel_for_defaults)).map_err(|e: ::lk_agents_abi::llm::provider_format::StrictError| <::lk_agents_abi::llm::provider_format::StrictError as crate::py_errors::HostException>::to_py_err(&e))?;
    ::pyo3::PyResult::Ok(crate::py_values::extra_to_py(py, &out)?.into_any())
}

#[pyfunction]
#[pyo3(signature = (value, schema, root = None))]
pub fn inject_schema_defaults<'py>(
    py: Python<'py>,
    value: Bound<'_, PyAny>,
    schema: Bound<'_, PyAny>,
    root: Option<Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let value = crate::py_values::value_from_py(value.as_any(), "value")?;
    let schema = crate::py_values::value_from_py(schema.as_any(), "schema")?;
    let root = root.map(|v| crate::py_values::value_from_py(v.as_any(), "root")).transpose()?;
    let out = crate::py_calls::detached(py, || <LlmAlgorithmsImpl as ::lk_agents_abi::llm::provider_format::host::LlmAlgorithms>::inject_schema_defaults(&value, &schema, root)).map_err(|e: ::lk_agents_abi::llm::schema::SchemaError| <::lk_agents_abi::llm::schema::SchemaError as crate::py_errors::HostException>::to_py_err(&e))?;
    crate::py_values::value_to_py(py, &out)
}

#[pyfunction]
#[pyo3(signature = (name, description, parameters, *, internally_tagged = false))]
pub fn build_legacy_openai_schema<'py>(
    py: Python<'py>,
    name: ::std::string::String,
    description: ::std::option::Option<::std::string::String>,
    parameters: Bound<'_, PyAny>,
    internally_tagged: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let parameters = crate::py_values::value_from_py(parameters.as_any(), "parameters")?;
    let out = crate::py_calls::detached(py, || {
        <LlmAlgorithmsImpl as ::lk_agents_abi::llm::provider_format::host::LlmAlgorithms>::build_legacy_openai_schema(&name, description, parameters, internally_tagged)
    });
    ::pyo3::PyResult::Ok(crate::py_values::extra_to_py(py, &out)?.into_any())
}

#[pyfunction]
#[pyo3(signature = (name, description, parameters))]
pub fn build_strict_openai_schema<'py>(
    py: Python<'py>,
    name: ::std::string::String,
    description: ::std::option::Option<::std::string::String>,
    parameters: Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let parameters = crate::py_values::value_from_py(parameters.as_any(), "parameters")?;
    let out = crate::py_calls::detached(py, || <LlmAlgorithmsImpl as ::lk_agents_abi::llm::provider_format::host::LlmAlgorithms>::build_strict_openai_schema(&name, description, &parameters)).map_err(|e: ::lk_agents_abi::llm::schema::SchemaError| <::lk_agents_abi::llm::schema::SchemaError as crate::py_errors::HostException>::to_py_err(&e))?;
    ::pyo3::PyResult::Ok(crate::py_values::extra_to_py(py, &out)?.into_any())
}

#[pyfunction]
#[pyo3(signature = (name, schema))]
pub fn to_openai_response_format<'py>(
    py: Python<'py>,
    name: ::std::string::String,
    schema: Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let schema = crate::py_values::value_from_py(schema.as_any(), "schema")?;
    let out = crate::py_calls::detached(py, || <LlmAlgorithmsImpl as ::lk_agents_abi::llm::provider_format::host::LlmAlgorithms>::to_openai_response_format(&name, &schema)).map_err(|e: ::lk_agents_abi::llm::schema::SchemaError| <::lk_agents_abi::llm::schema::SchemaError as crate::py_errors::HostException>::to_py_err(&e))?;
    ::pyo3::PyResult::Ok(crate::py_values::extra_to_py(py, &out)?.into_any())
}

#[pyfunction]
#[pyo3(signature = (raw))]
pub fn parse_function_arguments<'py>(
    py: Python<'py>,
    raw: ::std::string::String,
) -> PyResult<Bound<'py, PyAny>> {
    let out = crate::py_calls::detached(py, || <LlmAlgorithmsImpl as ::lk_agents_abi::llm::provider_format::host::LlmAlgorithms>::parse_function_arguments(&raw)).map_err(|e: ::lk_agents_abi::errors::Invalid| <::lk_agents_abi::errors::Invalid as crate::py_errors::HostException>::to_py_err(&e))?;
    ::pyo3::PyResult::Ok(crate::py_values::extra_to_py(py, &out)?.into_any())
}

#[pyfunction]
#[pyo3(signature = (parameters))]
pub fn inject_confirm_duplicate<'py>(
    py: Python<'py>,
    parameters: Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let parameters = crate::py_values::value_from_py(parameters.as_any(), "parameters")?;
    let out = crate::py_calls::detached(py, || {
        <LlmAlgorithmsImpl as ::lk_agents_abi::llm::provider_format::host::LlmAlgorithms>::inject_confirm_duplicate(&parameters)
    });
    ::pyo3::PyResult::Ok(crate::py_values::extra_to_py(py, &out)?.into_any())
}

// Declared in rust/crates/lk-agents-abi/src/llm/realtime.rs.
type RealtimeReportsImpl =
    <crate::generated::implementations::Selected as super::Implementations>::RealtimeReports;

fn _extract_realtime_reports_connection_metrics_acquire_time(
    obj: &Bound<'_, PyAny>,
) -> PyResult<RealtimeReportsConnectionMetricsAcquireTimeInput> {
    crate::py_values::number_from_py::<f64>(obj.as_any(), "acquire_time")
}
type RealtimeReportsConnectionMetricsAcquireTimeInput = f64;

/// `_report_connection_acquired`: the connection's timing as a `RealtimeModelMetrics` with zero
/// usage, stamped now.
#[pyfunction]
#[pyo3(signature = (model, provider, acquire_time))]
pub fn _core_realtime_connection_metrics<'py>(
    py: Python<'py>,
    model: ::std::string::String,
    provider: ::std::string::String,
    #[pyo3(from_py_with = _extract_realtime_reports_connection_metrics_acquire_time)] acquire_time: RealtimeReportsConnectionMetricsAcquireTimeInput,
) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::check_pid()?;
    let out = crate::py_calls::detached(py, || {
        <RealtimeReportsImpl as ::lk_agents_abi::llm::realtime::RealtimeReports>::connection_metrics(
            model,
            provider,
            acquire_time,
        )
    });
    crate::generated::records::metrics::realtime_model_metrics_to_py(py, out)
}

// Declared in rust/crates/lk-agents-abi/src/llm/realtime.rs.
type HostRealtimeModelImpl =
    <crate::generated::implementations::Selected as super::Implementations>::HostRealtimeModel;

/// A plugin's realtime model as the core's own: its session opens when the driver first asks and
/// is the same when asked again.
#[pyclass(frozen, name = "HostRealtimeModel", module = "livekit.agents._core")]
pub struct HostRealtimeModel(pub(crate) ::std::sync::Arc<HostRealtimeModelImpl>);

#[pymethods]
impl HostRealtimeModel {
    #[new]
    #[pyo3(signature = (model))]
    fn new(py: Python<'_>, model: Bound<'_, PyAny>) -> PyResult<HostRealtimeModel> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let model = crate::generated::llm::HostRealtimeProxy::from_host(model.as_any())?;
        let out = crate::py_calls::detached(py, || {
            <HostRealtimeModelImpl as ::lk_agents_abi::llm::realtime::HostRealtimeModel>::new(
                &env, model,
            )
        })
        .map_err(|e: ::lk_agents_abi::errors::HostError| {
            <::lk_agents_abi::errors::HostError as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        ::pyo3::PyResult::Ok(HostRealtimeModel(::std::sync::Arc::new(out)))
    }
}

// Wherever the host passes a `::lk_agents_abi::Realtime`, an instance of this class is itself.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::Realtime>(),
        read: |obj| match obj.cast::<HostRealtimeModel>() {
            Ok(this) => {
                let native: ::std::sync::Arc<dyn ::lk_agents_abi::Realtime> = this.get().0.clone();
                Ok(crate::py_objects::Taken::Native(::std::boxed::Box::new(native)))
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/realtime.rs.
type OpenAIRealtimeModelImpl =
    <crate::generated::implementations::Selected as super::Implementations>::OpenAIRealtimeModel;

#[pyclass(frozen, weakref, subclass, name = "OpenAIRealtimeModel", module = "livekit.agents._core")]
pub struct OpenAIRealtimeModel(
    pub(crate) ::std::sync::OnceLock<::std::sync::Arc<OpenAIRealtimeModelImpl>>,
);

#[pymethods]
impl OpenAIRealtimeModel {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(
        _args: &Bound<'_, ::pyo3::types::PyTuple>,
        _kwargs: Option<&Bound<'_, ::pyo3::types::PyDict>>,
    ) -> Self {
        Self(::std::sync::OnceLock::new())
    }

    /// Not given, `model`, `voice` and the session options are the dialect's defaults. The key
    /// and base URL fall back to the dialect's environment: for Azure (`azure_deployment` or
    /// `entra_token`), `AZURE_OPENAI_API_KEY` and `{azure_endpoint}/openai`, `azure_endpoint`
    /// else `AZURE_OPENAI_ENDPOINT`; for OpenAI, `OPENAI_API_KEY` and `OPENAI_BASE_URL`, else
    /// OpenAI's. `dialect`, `label` and `gateway` are the provider class's own. One instance
    /// serves every job it is handed to; a LiveKit Inference connection carries the identity of
    /// the job it runs for.
    #[pyo3(signature = (*, model = None, voice = None, modalities = None, tool_choice = crate::py_values::Omittable::NOT_GIVEN, base_url = None, input_audio_transcription = crate::py_values::Omittable::NOT_GIVEN, input_audio_noise_reduction = crate::py_values::Omittable::NOT_GIVEN, turn_detection = crate::py_values::Omittable::NOT_GIVEN, speed = crate::py_values::Omittable::NOT_GIVEN, tracing = crate::py_values::Omittable::NOT_GIVEN, truncation = crate::py_values::Omittable::NOT_GIVEN, reasoning = crate::py_values::Omittable::NOT_GIVEN, max_response_output_tokens = crate::py_values::Omittable::NOT_GIVEN, api_key = None, azure_deployment = None, azure_endpoint = None, entra_token = None, max_session_duration = crate::py_values::Omittable::NOT_GIVEN, conn_options = None, dialect = None, label = None, gateway = None))]
    fn __init__(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        model: ::std::option::Option<::std::string::String>,
        voice: Option<Bound<'_, PyAny>>,
        modalities: Option<Bound<'_, PyAny>>,
        tool_choice: crate::py_values::Omittable<'_>,
        base_url: ::std::option::Option<::std::string::String>,
        input_audio_transcription: crate::py_values::Omittable<'_>,
        input_audio_noise_reduction: crate::py_values::Omittable<'_>,
        turn_detection: crate::py_values::Omittable<'_>,
        speed: crate::py_values::Omittable<'_>,
        tracing: crate::py_values::Omittable<'_>,
        truncation: crate::py_values::Omittable<'_>,
        reasoning: crate::py_values::Omittable<'_>,
        max_response_output_tokens: crate::py_values::Omittable<'_>,
        api_key: ::std::option::Option<::std::string::String>,
        azure_deployment: ::std::option::Option<::std::string::String>,
        azure_endpoint: ::std::option::Option<::std::string::String>,
        entra_token: ::std::option::Option<::std::string::String>,
        max_session_duration: crate::py_values::Omittable<'_>,
        conn_options: Option<Bound<'_, PyAny>>,
        dialect: Option<Bound<'_, PyAny>>,
        label: ::std::option::Option<::std::string::String>,
        gateway: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let once = || {
            ::pyo3::exceptions::PyRuntimeError::new_err("OpenAIRealtimeModel.__init__ runs once")
        };
        if slf.get().0.get().is_some() {
            return Err(once());
        }
        let env = crate::process::env();
        let voice = voice
            .map(|v| crate::generated::records::realtime_options::voice_from_py(v.as_any()))
            .transpose()?;
        let modalities = modalities
            .map(|v| {
                v.try_iter().and_then(|items| {
                    items
                        .map(|item| {
                            let item = item?;
                            crate::generated::records::realtime_wire::modalities_from_py(
                                item.as_any(),
                            )
                        })
                        .collect::<PyResult<Vec<_>>>()
                })
            })
            .transpose()?;
        let tool_choice = tool_choice.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::from_representation::<
                    ::lk_agents_abi::ToolChoice,
                    ::serde_json::Value,
                >(crate::py_values::value_from_py(value.as_any(), "tool_choice")?))
                .map(Some)
            }
        })?;
        let input_audio_transcription = input_audio_transcription.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::audio_transcription_from_py(
                    value.as_any(),
                ))
                .map(Some)
            }
        })?;
        let input_audio_noise_reduction = input_audio_noise_reduction.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::noise_reduction_from_py(
                    value.as_any(),
                ))
                .map(Some)
            }
        })?;
        let turn_detection = turn_detection.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::turn_detection_from_py(
                    value.as_any(),
                ))
                .map(Some)
            }
        })?;
        let speed =
            speed.map(|value| crate::py_values::number_from_py::<f64>(value.as_any(), "speed"))?;
        let tracing = tracing.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::tracing_from_py(value.as_any()))
                    .map(Some)
            }
        })?;
        let truncation = truncation.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::truncation_from_py(value.as_any()))
                    .map(Some)
            }
        })?;
        let reasoning = reasoning.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::reasoning_from_py(value.as_any()))
                    .map(Some)
            }
        })?;
        let max_response_output_tokens = max_response_output_tokens.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::py_values::number_from_py::<u32>(
                    value.as_any(),
                    "max_response_output_tokens",
                ))
                .map(Some)
            }
        })?;
        let max_session_duration = max_session_duration.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::py_values::extract_at::<::std::time::Duration>(
                    value.as_any(),
                    "max_session_duration",
                ))
                .map(Some)
            }
        })?;
        let conn_options = conn_options
            .map(|v| crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
            .transpose()?;
        let dialect = dialect
            .map(|v| {
                crate::generated::records::realtime_options::realtime_provider_from_py(v.as_any())
            })
            .transpose()?;
        let gateway = gateway
            .map(|v| {
                crate::generated::records::realtime_options::inference_gateway_from_py(v.as_any())
            })
            .transpose()?;
        let out = crate::py_calls::detached(py, || <OpenAIRealtimeModelImpl as ::lk_agents_abi::llm::realtime::OpenAIRealtimeModel>::new(&env, model, voice, modalities, tool_choice, base_url, input_audio_transcription, input_audio_noise_reduction, turn_detection, speed, tracing, truncation, reasoning, max_response_output_tokens, api_key, azure_deployment, azure_endpoint, entra_token, max_session_duration, conn_options, dialect, label, gateway)).map_err(|e: ::lk_agents_abi::llm::realtime::RealtimeConfigurationError| <::lk_agents_abi::llm::realtime::RealtimeConfigurationError as crate::py_errors::HostException>::to_py_err(&e))?;
        slf.get().0.set(::std::sync::Arc::new(out)).map_err(|_| once())
    }

    #[getter]
    fn provider(&self, py: Python<'_>) -> PyResult<::std::string::String> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <OpenAIRealtimeModelImpl as ::lk_agents_abi::llm::realtime::OpenAIRealtimeModel>::provider(engine)
        });
        ::pyo3::PyResult::Ok(out)
    }

    #[getter]
    fn model(&self, py: Python<'_>) -> PyResult<::std::string::String> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <OpenAIRealtimeModelImpl as ::lk_agents_abi::llm::realtime::OpenAIRealtimeModel>::model(
                engine,
            )
        });
        ::pyo3::PyResult::Ok(out)
    }

    #[getter]
    fn label(&self, py: Python<'_>) -> PyResult<::std::string::String> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <OpenAIRealtimeModelImpl as ::lk_agents_abi::llm::realtime::OpenAIRealtimeModel>::label(
                engine,
            )
        });
        ::pyo3::PyResult::Ok(out)
    }

    #[getter]
    fn capabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let out = crate::py_calls::detached(py, || {
            <OpenAIRealtimeModelImpl as ::lk_agents_abi::llm::realtime::OpenAIRealtimeModel>::capabilities(engine)
        });
        crate::generated::records::realtime::realtime_capabilities_to_py(py, out)
    }

    /// The given options; every live session sends what changed.
    #[pyo3(name = "_core_update_options")]
    #[pyo3(signature = (*, voice = crate::py_values::Omittable::NOT_GIVEN, turn_detection = crate::py_values::Omittable::NOT_GIVEN, tool_choice = crate::py_values::Omittable::NOT_GIVEN, input_audio_transcription = crate::py_values::Omittable::NOT_GIVEN, input_audio_noise_reduction = crate::py_values::Omittable::NOT_GIVEN, max_response_output_tokens = crate::py_values::Omittable::NOT_GIVEN, speed = crate::py_values::Omittable::NOT_GIVEN, tracing = crate::py_values::Omittable::NOT_GIVEN, truncation = crate::py_values::Omittable::NOT_GIVEN, reasoning = crate::py_values::Omittable::NOT_GIVEN))]
    fn update_options(
        &self,
        py: Python<'_>,
        voice: crate::py_values::Omittable<'_>,
        turn_detection: crate::py_values::Omittable<'_>,
        tool_choice: crate::py_values::Omittable<'_>,
        input_audio_transcription: crate::py_values::Omittable<'_>,
        input_audio_noise_reduction: crate::py_values::Omittable<'_>,
        max_response_output_tokens: crate::py_values::Omittable<'_>,
        speed: crate::py_values::Omittable<'_>,
        tracing: crate::py_values::Omittable<'_>,
        truncation: crate::py_values::Omittable<'_>,
        reasoning: crate::py_values::Omittable<'_>,
    ) -> PyResult<()> {
        crate::py_calls::check_pid()?;
        let engine = self.engine()?;
        let voice = voice.map(|value| {
            crate::generated::records::realtime_options::voice_from_py(value.as_any())
        })?;
        let turn_detection = turn_detection.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::turn_detection_from_py(
                    value.as_any(),
                ))
                .map(Some)
            }
        })?;
        let tool_choice = tool_choice.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::from_representation::<
                    ::lk_agents_abi::ToolChoice,
                    ::serde_json::Value,
                >(crate::py_values::value_from_py(value.as_any(), "tool_choice")?))
                .map(Some)
            }
        })?;
        let input_audio_transcription = input_audio_transcription.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::audio_transcription_from_py(
                    value.as_any(),
                ))
                .map(Some)
            }
        })?;
        let input_audio_noise_reduction = input_audio_noise_reduction.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::noise_reduction_from_py(
                    value.as_any(),
                ))
                .map(Some)
            }
        })?;
        let max_response_output_tokens = max_response_output_tokens.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::py_values::number_from_py::<u32>(
                    value.as_any(),
                    "max_response_output_tokens",
                ))
                .map(Some)
            }
        })?;
        let speed =
            speed.map(|value| crate::py_values::number_from_py::<f64>(value.as_any(), "speed"))?;
        let tracing = tracing.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::tracing_from_py(value.as_any()))
                    .map(Some)
            }
        })?;
        let truncation = truncation.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::truncation_from_py(value.as_any()))
                    .map(Some)
            }
        })?;
        let reasoning = reasoning.map(|value| {
            if value.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::realtime_options::reasoning_from_py(value.as_any()))
                    .map(Some)
            }
        })?;
        crate::py_calls::detached(py, || {
            <OpenAIRealtimeModelImpl as ::lk_agents_abi::llm::realtime::OpenAIRealtimeModel>::update_options(engine, voice, turn_detection, tool_choice, input_audio_transcription, input_audio_noise_reduction, max_response_output_tokens, speed, tracing, truncation, reasoning)
        });
        Ok(())
    }
}

impl OpenAIRealtimeModel {
    /// The implementation its `__init__` built.
    pub(crate) fn engine(&self) -> PyResult<&::std::sync::Arc<OpenAIRealtimeModelImpl>> {
        self.0.get().ok_or_else(|| crate::py_objects::unbuilt("OpenAIRealtimeModel"))
    }
}

// Wherever the host passes a `::lk_agents_abi::Realtime`, an instance of this class is itself once built.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::Realtime>(),
        read: |obj| match obj.cast::<OpenAIRealtimeModel>() {
            Ok(this) => {
                let engine = this.get().0.get().cloned().map(|engine| -> ::std::sync::Arc<dyn ::lk_agents_abi::Realtime> { engine });
                crate::py_objects::built(obj, engine, "OpenAIRealtimeModel")
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/to_dict.rs.
type ChatContextDictImpl =
    <crate::generated::implementations::Selected as super::Implementations>::ChatContextDict;

/// ``{"items": [...]}``, each item's JSON dump. Media content needs its exclusion; with
/// ``strip_markup`` the ``<expr/>`` dialect is stripped from assistant messages.
#[pyfunction]
#[pyo3(signature = (items, *, exclude_image = true, exclude_audio = true, exclude_timestamp = true, exclude_function_call = false, exclude_metrics = false, exclude_config_update = false, strip_markup = false))]
pub fn chat_ctx_to_dict<'py>(
    py: Python<'py>,
    items: Bound<'_, PyAny>,
    exclude_image: bool,
    exclude_audio: bool,
    exclude_timestamp: bool,
    exclude_function_call: bool,
    exclude_metrics: bool,
    exclude_config_update: bool,
    strip_markup: bool,
) -> PyResult<Bound<'py, PyAny>> {
    crate::py_calls::check_pid()?;
    let items = items.try_iter().and_then(|items| {
        items
            .map(|item| {
                let item = item?;
                crate::generated::records::chat_items::chat_item_from_py(item.as_any())
            })
            .collect::<PyResult<Vec<_>>>()
    })?;
    let out = crate::py_calls::detached(py, || {
        <ChatContextDictImpl as ::lk_agents_abi::llm::to_dict::ChatContextDict>::chat_ctx_to_dict(
            items,
            exclude_image,
            exclude_audio,
            exclude_timestamp,
            exclude_function_call,
            exclude_metrics,
            exclude_config_update,
            strip_markup,
        )
    })
    .map_err(|e: ::lk_agents_abi::ToDictError| {
        <::lk_agents_abi::ToDictError as crate::py_errors::HostException>::to_py_err(&e)
    })?;
    ::pyo3::PyResult::Ok(crate::py_values::extra_to_py(py, &out)?.into_any())
}

// Declared in rust/crates/lk-agents-abi/src/llm/tool_executor.rs.
type ToolReportsImpl =
    <crate::generated::implementations::Selected as super::Implementations>::ToolReports;

/// What a tool's body returned or raised, classified for the core, which decides what the
/// model reads and whether it replies.
#[pyfunction]
#[pyo3(signature = (value))]
pub fn tool_report<'py>(py: Python<'py>, value: Bound<'_, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let value = crate::generated::records::tool_report::tool_return_from_py(value.as_any())?;
    let out = crate::py_calls::detached(py, || {
        <ToolReportsImpl as ::lk_agents_abi::llm::tool_executor::ToolReports>::tool_report(value)
    });
    crate::generated::records::tool_report::tool_report_to_py(py, out)
}

// Declared in rust/crates/lk-agents-abi/src/llm/llm.rs.
type ChatRequestImpl =
    <crate::generated::implementations::Selected as super::Implementations>::ChatRequestView;
type ChatRequestViewToolNamesOutput = ::std::vec::Vec<::std::string::String>;
type ChatRequestViewParallelToolCallsOutput = ::std::option::Option<bool>;
type ChatRequestViewInferenceClassOutput = ::std::option::Option<::std::string::String>;

/// The request as a host `LLM._core_chat` reads it: a `_core.ChatRequest` handle over a clone. The
/// host objects cross as themselves, and the context as its `ChatContext.to_dict()` form, read only
/// when the request carries no host context of its own.
#[pyclass(frozen, name = "ChatRequest", module = "livekit.agents._core")]
pub struct ChatRequest(pub(crate) ::std::sync::Arc<ChatRequestImpl>);

#[pymethods]
impl ChatRequest {
    /// The host's canonical `llm.ChatContext`, when the request came from one.
    #[getter]
    fn chat_ctx_host<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<::std::option::Option<Bound<'py, PyAny>>> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ChatRequestImpl as ::lk_agents_abi::llm::types::ChatRequestView>::chat_ctx_host(
                &self.0,
            )
        });
        out.map(|value| crate::py_objects::object_ref_to_py(py, value)).transpose()
    }

    /// `ChatContext.to_dict()` of the request's context, timestamps kept (images and audio are not
    /// rendered): the context of a request the core minted itself.
    #[getter]
    fn chat_ctx<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ChatRequestImpl as ::lk_agents_abi::llm::types::ChatRequestView>::chat_ctx(&self.0)
        })
        .map_err(|e: ::lk_agents_abi::ToDictError| {
            <::lk_agents_abi::ToDictError as crate::py_errors::HostException>::to_py_err(&e)
        })?;
        ::pyo3::PyResult::Ok(crate::py_values::extra_to_py(py, &out)?.into_any())
    }

    /// The names of the tools this turn offers, in order: the host pool is narrowed to these.
    #[getter]
    fn tool_names(&self, py: Python<'_>) -> PyResult<ChatRequestViewToolNamesOutput> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ChatRequestImpl as ::lk_agents_abi::llm::types::ChatRequestView>::tool_names(&self.0)
        });
        ::pyo3::PyResult::Ok(out)
    }

    /// Canonical declarations of every function offered by this request, including tools
    /// executed by the core that have no callable object in the host pool.
    #[getter]
    fn function_schemas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ChatRequestImpl as ::lk_agents_abi::llm::types::ChatRequestView>::function_schemas(
                &self.0,
            )
        });
        ::pyo3::PyResult::Ok(
            ::pyo3::types::PyList::new(
                py,
                out.into_iter()
                    .map(|x| {
                        crate::generated::records::tool_context::raw_function_description_to_py(
                            py, x,
                        )
                    })
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any(),
        )
    }

    /// The host's live `list[Tool]` pool.
    #[getter]
    fn tools_host<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<::std::option::Option<Bound<'py, PyAny>>> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ChatRequestImpl as ::lk_agents_abi::llm::types::ChatRequestView>::tools_host(&self.0)
        });
        out.map(|value| crate::py_objects::object_ref_to_py(py, value)).transpose()
    }

    /// The pools the session added on top of the agent's.
    #[getter]
    fn tools_host_extra<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ChatRequestImpl as ::lk_agents_abi::llm::types::ChatRequestView>::tools_host_extra(
                &self.0,
            )
        });
        ::pyo3::PyResult::Ok(
            ::pyo3::types::PyList::new(
                py,
                out.into_iter()
                    .map(|x| crate::py_objects::object_ref_to_py(py, x))
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any(),
        )
    }

    #[getter]
    fn parallel_tool_calls(
        &self,
        py: Python<'_>,
    ) -> PyResult<ChatRequestViewParallelToolCallsOutput> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ChatRequestImpl as ::lk_agents_abi::llm::types::ChatRequestView>::parallel_tool_calls(
                &self.0,
            )
        });
        ::pyo3::PyResult::Ok(out)
    }

    #[getter]
    fn tool_choice<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<::std::option::Option<Bound<'py, PyAny>>> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ChatRequestImpl as ::lk_agents_abi::llm::types::ChatRequestView>::tool_choice(&self.0)
        });
        out.map(|value| {
            ::pyo3::PyResult::Ok({
                let scalar: ::serde_json::Value = value.into();
                crate::py_values::value_to_py(py, &scalar)?
            })
        })
        .transpose()
    }

    #[getter]
    fn extra<'py>(&self, py: Python<'py>) -> PyResult<::std::option::Option<Bound<'py, PyAny>>> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ChatRequestImpl as ::lk_agents_abi::llm::types::ChatRequestView>::extra(&self.0)
        });
        out.map(|value| ::pyo3::PyResult::Ok(crate::py_values::extra_to_py(py, &value)?.into_any()))
            .transpose()
    }

    #[getter]
    fn inference_class(&self, py: Python<'_>) -> PyResult<ChatRequestViewInferenceClassOutput> {
        crate::py_calls::check_pid()?;
        let out = crate::py_calls::detached(py, || {
            <ChatRequestImpl as ::lk_agents_abi::llm::types::ChatRequestView>::inference_class(
                &self.0,
            )
        });
        ::pyo3::PyResult::Ok(out)
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/llm.rs.
type ToolNameFunctionsImpl =
    <crate::generated::implementations::Selected as super::Implementations>::ToolNameFunctions;

/// `names`, one per tool (the same tool listed twice is one tool): refuses the first name
/// two tools share.
#[pyfunction]
#[pyo3(signature = (names))]
pub fn check_tool_names(
    py: Python<'_>,
    names: ::std::vec::Vec<::std::string::String>,
) -> PyResult<()> {
    crate::py_calls::detached(py, || <ToolNameFunctionsImpl as ::lk_agents_abi::llm::types::ToolNameFunctions>::check_tool_names(names)).map_err(|e: ::lk_agents_abi::llm::types::DuplicateToolName| <::lk_agents_abi::llm::types::DuplicateToolName as crate::py_errors::HostException>::to_py_err(&e))?;
    Ok(())
}

// Declared in rust/crates/lk-agents-abi/src/llm/toolsets.rs.
type CoreToolsetLifetimeImpl =
    <crate::generated::implementations::Selected as super::Implementations>::ToolsetLifetime;

#[pyclass(frozen, name = "_core_ToolsetLifetime", module = "livekit.agents._core")]
pub struct CoreToolsetLifetime(pub(crate) ::std::sync::Arc<CoreToolsetLifetimeImpl>);

#[pymethods]
impl CoreToolsetLifetime {
    #[new]
    fn new(py: Python<'_>) -> PyResult<CoreToolsetLifetime> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let out = crate::py_calls::detached(py, || {
            <CoreToolsetLifetimeImpl as ::lk_agents_abi::llm::toolsets::ToolsetLifetime>::new(&env)
        });
        ::pyo3::PyResult::Ok(CoreToolsetLifetime(::std::sync::Arc::new(out)))
    }
}

// Wherever the host passes a `::lk_agents_abi::llm::toolsets::Lifetime`, an instance of this class is itself.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::llm::toolsets::Lifetime>(),
        read: |obj| match obj.cast::<CoreToolsetLifetime>() {
            Ok(this) => {
                let native: ::std::sync::Arc<dyn ::lk_agents_abi::llm::toolsets::Lifetime> = this.get().0.clone();
                Ok(crate::py_objects::Taken::Native(::std::boxed::Box::new(native)))
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/toolsets.rs.
type CoreToolsetGroupImpl =
    <crate::generated::implementations::Selected as super::Implementations>::ToolsetGroup;

#[pyclass(frozen, name = "_core_ToolsetGroup", module = "livekit.agents._core")]
pub struct CoreToolsetGroup(pub(crate) ::std::sync::Arc<CoreToolsetGroupImpl>);

#[pymethods]
impl CoreToolsetGroup {
    #[new]
    #[pyo3(signature = (toolsets))]
    fn new(py: Python<'_>, toolsets: Bound<'_, PyAny>) -> PyResult<CoreToolsetGroup> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let toolsets = toolsets.try_iter().and_then(|items| {
            items
                .map(|item| {
                    let item = item?;
                    crate::generated::llm::ToolsetHooksProxy::from_host(item.as_any())
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let out = crate::py_calls::detached(py, || {
            <CoreToolsetGroupImpl as ::lk_agents_abi::llm::toolsets::ToolsetGroup>::new(
                &env, toolsets,
            )
        });
        ::pyo3::PyResult::Ok(CoreToolsetGroup(::std::sync::Arc::new(out)))
    }

    fn start<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let () = <CoreToolsetGroupImpl as ::lk_agents_abi::llm::toolsets::ToolsetGroup>::start(
                &this,
            )
            .await
            .map_err(|e: ::lk_agents_abi::errors::HostError| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::HostException>::to_py_err(
                    &e,
                )
            })?;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }

    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let () = <CoreToolsetGroupImpl as ::lk_agents_abi::llm::toolsets::ToolsetGroup>::aclose(&this, )
                .await.map_err(|e: ::lk_agents_abi::errors::HostError| <::lk_agents_abi::errors::HostError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }
}

// Wherever the host passes a `::lk_agents_abi::llm::toolsets::LeaseGroup`, an instance of this class is itself.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::llm::toolsets::LeaseGroup>(),
        read: |obj| match obj.cast::<CoreToolsetGroup>() {
            Ok(this) => {
                let native: ::std::sync::Arc<dyn ::lk_agents_abi::llm::toolsets::LeaseGroup> = this.get().0.clone();
                Ok(crate::py_objects::Taken::Native(::std::boxed::Box::new(native)))
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/toolsets.rs.
type CoreToolsetScopesImpl =
    <crate::generated::implementations::Selected as super::Implementations>::ToolsetScopes;

fn _extract_toolset_scopes_acquire_scope(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ToolsetScopesAcquireScopeInput> {
    crate::py_values::number_from_py::<u64>(obj.as_any(), "scope")
}
type ToolsetScopesAcquireScopeInput = u64;

fn _extract_toolset_scopes_release_scope(
    obj: &Bound<'_, PyAny>,
) -> PyResult<ToolsetScopesReleaseScopeInput> {
    if obj.is_none() {
        Ok(None)
    } else {
        (crate::py_values::number_from_py::<u64>(obj.as_any(), "scope")).map(Some)
    }
}
type ToolsetScopesReleaseScopeInput = ::std::option::Option<u64>;

#[pyclass(frozen, name = "_core_ToolsetScopes", module = "livekit.agents._core")]
pub struct CoreToolsetScopes(pub(crate) ::std::sync::Arc<CoreToolsetScopesImpl>);

#[pymethods]
impl CoreToolsetScopes {
    #[new]
    fn new(py: Python<'_>) -> PyResult<CoreToolsetScopes> {
        crate::py_calls::check_pid()?;
        let env = crate::process::env();
        let out = crate::py_calls::detached(py, || {
            <CoreToolsetScopesImpl as ::lk_agents_abi::llm::toolsets::ToolsetScopes>::new(&env)
        });
        ::pyo3::PyResult::Ok(CoreToolsetScopes(::std::sync::Arc::new(out)))
    }

    /// Zero is the whole-session scope; other IDs are stable host agent identities.
    #[pyo3(signature = (scope, toolsets))]
    fn acquire<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = _extract_toolset_scopes_acquire_scope)]
        scope: ToolsetScopesAcquireScopeInput,
        toolsets: Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let toolsets = toolsets.try_iter().and_then(|items| {
            items
                .map(|item| {
                    let item = item?;
                    crate::generated::llm::ToolsetHooksProxy::from_host(item.as_any())
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let out = <CoreToolsetScopesImpl as ::lk_agents_abi::llm::toolsets::ToolsetScopes>::acquire(&this, scope, toolsets)
                .await.map_err(|e: ::lk_agents_abi::errors::HostError| <::lk_agents_abi::errors::HostError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any(out, py))
        })
    }

    /// End the oldest outstanding activation of that agent, or every scope on shutdown.
    #[pyo3(signature = (scope))]
    fn release<'py>(
        &self,
        py: Python<'py>,
        #[pyo3(from_py_with = _extract_toolset_scopes_release_scope)]
        scope: ToolsetScopesReleaseScopeInput,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::py_calls::check_pid()?;
        let this = ::std::sync::Arc::clone(&self.0);
        crate::py_calls::future_into_py(py, async move {
            let () = <CoreToolsetScopesImpl as ::lk_agents_abi::llm::toolsets::ToolsetScopes>::release(&this, scope)
                .await.map_err(|e: ::lk_agents_abi::errors::HostError| <::lk_agents_abi::errors::HostError as crate::py_errors::HostException>::to_py_err(&e))?;
            Python::attach(|py| ::pyo3::IntoPyObjectExt::into_py_any((), py))
        })
    }
}

// Wherever the host passes a `::lk_agents_abi::llm::toolsets::ScopesPort`, an instance of this class is itself.
inventory::submit! {
    crate::py_objects::HostNative {
        trait_id: || ::std::any::TypeId::of::<dyn ::lk_agents_abi::llm::toolsets::ScopesPort>(),
        read: |obj| match obj.cast::<CoreToolsetScopes>() {
            Ok(this) => {
                let native: ::std::sync::Arc<dyn ::lk_agents_abi::llm::toolsets::ScopesPort> = this.get().0.clone();
                Ok(crate::py_objects::Taken::Native(::std::boxed::Box::new(native)))
            }
            Err(_) => Ok(crate::py_objects::Taken::Other),
        },
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/decisions.rs.

/// [`::lk_agents_abi::llm::decisions::DecisionModel`] over a host `livekit.agents.llm.DecisionModel`.
#[derive(Clone)]
pub struct DecisionModelProxy {
    host: crate::py_objects::HostObject,
    /// The host's running loop and a copy of its context, captured when it was taken;
    /// none when taken with no running loop: each call then runs in its driving operation's.
    context: ::std::option::Option<::lk_agents_abi::utils::host_ref::HostRef>,
    label: ::std::string::String,
    capabilities: ::lk_agents_abi::llm::decisions::DecisionCapabilities,
}

impl DecisionModelProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::decisions::DecisionModel>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::decisions::DecisionModel>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::decisions::DecisionModel>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::decisions::DecisionModel>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::llm::decisions::DecisionModel>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::llm::decisions::DecisionModel>(obj)?
            .is_some()
        {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `DecisionModel` is shared, never handed over to be owned",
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
        let label = {
            let v = crate::py_calls::read(obj, "_core_label")?;
            v.extract::<::std::string::String>()?
        };
        let capabilities = {
            let v = crate::py_calls::read(obj, "_core_capabilities")?;
            crate::generated::records::decisions::decision_capabilities_from_py(v.as_any())?
        };
        Ok(DecisionModelProxy { host, context, label, capabilities })
    }
}

impl ::lk_agents_abi::llm::decisions::DecisionModel for DecisionModelProxy {
    fn label(&self) -> ::std::string::String {
        ::std::clone::Clone::clone(&self.label)
    }

    fn read_id(
        &self,
    ) -> ::std::result::Result<
        ::std::option::Option<::lk_agents_abi::ProviderId>,
        ::lk_agents_abi::errors::HostError,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_id")?,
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
            let out = (context
                .as_ref()
                .map(|context| out.returned_context(py, context))
                .transpose()
                .and_then(|context| {
                    crate::py_calls::returning(context, || {
                        if o.is_none() {
                            Ok(None)
                        } else {
                            (crate::generated::records::types::provider_id_from_py(o.as_any()))
                                .map(Some)
                        }
                    })
                }))
            .map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(out)
        })
    }

    fn capabilities(&self) -> ::lk_agents_abi::llm::decisions::DecisionCapabilities {
        ::std::clone::Clone::clone(&self.capabilities)
    }

    fn metrics<'a>(
        &'a self,
        cx: &::lk_agents_abi::telemetry::Cx,
        metrics: ::lk_agents_abi::metrics::base::DecisionMetrics,
    ) -> ::lk_agents_abi::BoxFuture<'a, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let metrics_arg = metrics;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "DecisionModel._core_metrics",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [crate::generated::records::metrics::decision_metrics_to_py(py, metrics_arg)?];
                Ok((
                    host.bind(py)?.getattr("_core_metrics")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn attempt<'a>(
        &'a self,
        cx: &::lk_agents_abi::telemetry::Cx,
        cancel: ::std::sync::Arc<dyn ::lk_agents_abi::invoke::Cancellation>,
        batch: &::lk_agents_abi::llm::decisions::DecisionBatch,
        conn_options: ::lk_agents_abi::ApiConnectOptions,
    ) -> ::lk_agents_abi::BoxFuture<
        'a,
        ::std::result::Result<
            ::lk_agents_abi::llm::decisions::DecisionResponse,
            ::lk_agents_abi::errors::ProviderError,
        >,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let batch_arg = ::std::clone::Clone::clone(batch);
        let conn_options_arg = conn_options;
        let started = ::lk_agents_runtime::host::call_cancellable(
            &crate::py_calls::Entry,
            "DecisionModel._core_attempt",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            cancel,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] = [
                    crate::generated::records::decision_request::decision_batch_to_py(
                        py, batch_arg,
                    )?,
                    crate::generated::records::connect::api_connect_options_to_py(
                        py,
                        conn_options_arg,
                    )?,
                ];
                Ok((
                    host.bind(py)?.getattr("_core_attempt")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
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
                let out = (context.as_ref().map(|context| out.returned_context(py, context)).transpose().and_then(|context| crate::py_calls::returning(context, || crate::generated::records::decisions::decision_response_from_py(o.as_any())))).map_err(|e| <::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/duplex.rs.

/// [`::lk_agents_abi::llm::duplex::AudioGate`] over a host `livekit.agents.llm.AudioGate`.
#[derive(Clone)]
pub struct AudioGateProxy {
    host: crate::py_objects::HostObject,
}

impl AudioGateProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::AudioGate>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::AudioGate>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::AudioGate>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::AudioGate>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::llm::duplex::AudioGate>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::AudioGate>(obj)?.is_some()
        {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `AudioGate` is shared, never handed over to be owned",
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
        let _ = context;
        Ok(AudioGateProxy { host })
    }
}

impl ::lk_agents_abi::llm::duplex::AudioGate for AudioGateProxy {
    fn update(
        &self,
        frame: ::lk_agents_abi::AudioFrame,
    ) -> ::std::result::Result<bool, ::lk_agents_abi::errors::HostError> {
        let host = ::std::clone::Clone::clone(&self.host);
        let frame_arg = frame;
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [crate::generated::records::rtc_frames::audio_frame_to_py(py, frame_arg)?];
                Ok((
                    host.bind(py)?.getattr("update")?,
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

    fn deactivate(&self) -> ::std::result::Result<(), ::lk_agents_abi::errors::HostError> {
        let host = ::std::clone::Clone::clone(&self.host);
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("deactivate")?,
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
            let () = ({
                let _ = o;
                ::pyo3::PyResult::Ok(())
            })
            .map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(())
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/duplex.rs.

/// [`::lk_agents_abi::llm::duplex::DuplexHost`] over a host `livekit.agents.llm.duplex.DuplexModel`.
#[derive(Clone)]
pub struct DuplexHostProxy {
    host: crate::py_objects::HostObject,
    /// The host's running loop and a copy of its context, captured when it was taken;
    /// none when taken with no running loop: each call then runs in its driving operation's.
    context: ::std::option::Option<::lk_agents_abi::utils::host_ref::HostRef>,
}

impl DuplexHostProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::DuplexHost>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::DuplexHost>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::DuplexHost>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::DuplexHost>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::llm::duplex::DuplexHost>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::DuplexHost>(obj)?.is_some()
        {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `DuplexHost` is shared, never handed over to be owned",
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
        Ok(DuplexHostProxy { host, context })
    }
}

impl ::lk_agents_abi::llm::duplex::DuplexHost for DuplexHostProxy {
    fn label(
        &self,
    ) -> ::std::result::Result<::std::string::String, ::lk_agents_abi::errors::HostError> {
        let host = ::std::clone::Clone::clone(&self.host);
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] =
                    [host.bind(py)?, ::pyo3::types::PyString::new(py, "label").into_any()];
                Ok((
                    py.import("builtins")?.getattr("getattr")?,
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
            let out = (o.extract::<::std::string::String>()).map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(out)
        })
    }

    fn capabilities(
        &self,
    ) -> ::std::result::Result<
        ::lk_agents_abi::llm::duplex::DuplexCapabilities,
        ::lk_agents_abi::errors::HostError,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] =
                    [host.bind(py)?, ::pyo3::types::PyString::new(py, "capabilities").into_any()];
                Ok((
                    py.import("builtins")?.getattr("getattr")?,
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
            let out = (context
                .as_ref()
                .map(|context| out.returned_context(py, context))
                .transpose()
                .and_then(|context| {
                    crate::py_calls::returning(context, || {
                        crate::generated::records::duplex::duplex_capabilities_from_py(o.as_any())
                    })
                }))
            .map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(out)
        })
    }

    fn gate(
        &self,
    ) -> ::std::result::Result<
        ::std::option::Option<::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::AudioGate>>,
        ::lk_agents_abi::errors::HostError,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("audio_gate")?,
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
            let Some(context) = context.as_ref() else {
                return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &::pyo3::exceptions::PyRuntimeError::new_err("DuplexHost.audio_gate: the call captured no host context")));
            };
            let context = &out.returned_context(py, context).map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            let o = out.value.bind(py);
            let out = (if o.is_none() {
                ::pyo3::PyResult::Ok(None)
            } else {
                (super::llm::AudioGateProxy::in_context(o.as_any(), context)).map(Some)
            })
            .map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(out)
        })
    }

    fn session(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        tools: ::std::option::Option<::lk_agents_abi::HostRef>,
    ) -> ::lk_agents_abi::BoxFuture<
        '_,
        ::std::result::Result<
            ::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::DuplexSession>,
            ::lk_agents_abi::errors::HostError,
        >,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let tools_arg = tools;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "DuplexHost._core_session",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] = [match tools_arg {
                    None => py.None().into_bound(py),
                    Some(x) => crate::py_objects::object_ref_to_py(py, x)?,
                }];
                Ok((
                    host.bind(py)?.getattr("_core_session")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let Some(context) = context.as_ref() else {
                    return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &::pyo3::exceptions::PyRuntimeError::new_err("DuplexHost._core_session: the call captured no host context")));
                };
                let context = &out.returned_context(py, context).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                let o = out.value.bind(py);
                let out = (super::llm::DuplexSessionProxy::in_context(o.as_any(), context)).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/duplex.rs.

/// [`::lk_agents_abi::llm::duplex::DuplexSession`] over a host `livekit.agents._bindings._DuplexSession`.
#[derive(Clone)]
pub struct DuplexSessionProxy {
    host: crate::py_objects::HostObject,
    /// The host's running loop and a copy of its context, captured when it was taken;
    /// none when taken with no running loop: each call then runs in its driving operation's.
    context: ::std::option::Option<::lk_agents_abi::utils::host_ref::HostRef>,
    input: ::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::DuplexInputQueue>,
    /// The host iterator `next_audio` pulls, opened by its first pull.
    next_audio_iter: ::std::sync::Arc<::pyo3::sync::PyOnceLock<Py<PyAny>>>,
}

impl DuplexSessionProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::DuplexSession>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::DuplexSession>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::DuplexSession>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::DuplexSession>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::llm::duplex::DuplexSession>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::DuplexSession>(obj)?
            .is_some()
        {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `DuplexSession` is shared, never handed over to be owned",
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
        let input = {
            let v = obj.getattr("plugin")?.getattr("_input")?;
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::DuplexInputQueue>(
                v.as_any(),
            )
            .and_then(|native| {
                native.ok_or_else(|| {
                    ::pyo3::exceptions::PyTypeError::new_err(concat!(
                        "DuplexSession.plugin._input",
                        ": expected a native DuplexInput"
                    ))
                })
            })?
        };
        Ok(DuplexSessionProxy {
            host,
            context,
            input,
            next_audio_iter: ::std::sync::Arc::new(::pyo3::sync::PyOnceLock::new()),
        })
    }
}

impl ::lk_agents_abi::llm::duplex::DuplexSession for DuplexSessionProxy {
    fn input(&self) -> &::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::DuplexInputQueue> {
        &self.input
    }

    fn configure(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        instructions: ::std::option::Option<::std::string::String>,
        items: ::std::option::Option<::std::vec::Vec<::lk_agents_abi::ChatItem>>,
        names: ::std::vec::Vec<::std::string::String>,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let instructions_arg = instructions;
        let items_arg = items;
        let names_arg = names;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "DuplexSession._core_configure",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 3] = [
                    ::pyo3::IntoPyObjectExt::into_bound_py_any(instructions_arg, py)?,
                    match items_arg {
                        None => py.None().into_bound(py),
                        Some(x) => ::pyo3::types::PyList::new(
                            py,
                            x.into_iter()
                                .map(|x| {
                                    crate::generated::records::chat_items::chat_item_to_py(py, x)
                                })
                                .collect::<PyResult<Vec<_>>>()?,
                        )?
                        .into_any(),
                    },
                    ::pyo3::IntoPyObjectExt::into_bound_py_any(names_arg, py)?,
                ];
                Ok((
                    host.bind(py)?.getattr("_core_configure")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn update_instructions(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        instructions: ::std::string::String,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let instructions_arg = instructions;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "DuplexSession.plugin._update_instructions",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [::pyo3::IntoPyObjectExt::into_bound_py_any(instructions_arg, py)?];
                Ok((
                    host.bind(py)?.getattr("plugin")?.getattr("_update_instructions")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn append_items(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        items: ::std::vec::Vec<::lk_agents_abi::ChatItem>,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let items_arg = items;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "DuplexSession.plugin._append_items",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] = [::pyo3::types::PyList::new(
                    py,
                    items_arg
                        .into_iter()
                        .map(|x| crate::generated::records::chat_items::chat_item_to_py(py, x))
                        .collect::<PyResult<Vec<_>>>()?,
                )?
                .into_any()];
                Ok((
                    host.bind(py)?.getattr("plugin")?.getattr("_append_items")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn update_tools(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        names: ::std::vec::Vec<::std::string::String>,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let names_arg = names;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "DuplexSession._core_update_tools",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [::pyo3::IntoPyObjectExt::into_bound_py_any(names_arg, py)?];
                Ok((
                    host.bind(py)?.getattr("_core_update_tools")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn generate(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        instructions: ::std::option::Option<::std::string::String>,
        tool_choice: ::std::option::Option<::lk_agents_abi::ToolChoice>,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let instructions_arg = instructions;
        let tool_choice_arg = tool_choice;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "DuplexSession._core_generate",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] = [
                    ::pyo3::IntoPyObjectExt::into_bound_py_any(instructions_arg, py)?,
                    match tool_choice_arg {
                        None => py.None().into_bound(py),
                        Some(x) => {
                            let scalar: ::serde_json::Value = x.into();
                            crate::py_values::value_to_py(py, &scalar)?
                        }
                    },
                ];
                Ok((
                    host.bind(py)?.getattr("_core_generate")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn next_audio(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
    ) -> ::lk_agents_abi::BoxFuture<
        '_,
        ::std::result::Result<
            ::std::option::Option<::lk_agents_abi::llm::duplex::DuplexAudio>,
            ::lk_agents_abi::errors::HostError,
        >,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let iterator = ::std::sync::Arc::clone(&self.next_audio_iter);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "DuplexSession.plugin.audio_stream",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] = [
                    iterator
                        .get_or_try_init(py, || {
                            crate::py_calls::call(
                                &py.import("builtins")?.getattr("aiter")?,
                                (host.bind(py)?.getattr("plugin")?.getattr("audio_stream")?,),
                                None,
                            )
                            .map(::pyo3::Bound::unbind)
                        })?
                        .bind(py)
                        .clone(),
                    py.None().into_bound(py),
                ];
                Ok((
                    py.import("builtins")?.getattr("anext")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let out = (context.as_ref().map(|context| out.returned_context(py, context)).transpose().and_then(|context| crate::py_calls::returning(context, || if o.is_none() { Ok(None) } else { (crate::generated::records::duplex::duplex_audio_frame_from_py(o.as_any())).map(Some) }))).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }

    fn next_event(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
    ) -> ::lk_agents_abi::BoxFuture<
        '_,
        ::std::result::Result<
            ::std::option::Option<::lk_agents_abi::llm::duplex::DuplexEvent>,
            ::lk_agents_abi::errors::HostError,
        >,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "DuplexSession.events.get",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("events")?.getattr("get")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let out = (context.as_ref().map(|context| out.returned_context(py, context)).transpose().and_then(|context| crate::py_calls::returning(context, || if o.is_none() { Ok(None) } else { (crate::generated::records::duplex::duplex_event_from_py(o.as_any())).map(Some) }))).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }

    fn close_plugin(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "DuplexSession.plugin.aclose",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("plugin")?.getattr("aclose")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn aclose(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "DuplexSession._core_aclose",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_aclose")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/duplex.rs.

/// [`::lk_agents_abi::llm::duplex::AudioGateFactory`] over a host `collections.abc.Callable`.
#[derive(Clone)]
pub struct AudioGateFactoryProxy {
    host: crate::py_objects::HostObject,
}

impl AudioGateFactoryProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::AudioGateFactory>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::AudioGateFactory>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::AudioGateFactory>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::AudioGateFactory>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::llm::duplex::AudioGateFactory>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::llm::duplex::AudioGateFactory>(obj)?
            .is_some()
        {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `AudioGateFactory` is shared, never handed over to be owned",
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
        let _ = context;
        Ok(AudioGateFactoryProxy { host })
    }
}

impl ::lk_agents_abi::llm::duplex::AudioGateFactory for AudioGateFactoryProxy {
    fn create(
        &self,
    ) -> ::std::result::Result<
        ::std::sync::Arc<dyn ::lk_agents_abi::llm::duplex::AudioGate>,
        ::lk_agents_abi::errors::HostError,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("__call__")?,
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
            let out = (crate::generated::llm::AudioGateProxy::from_host(o.as_any())).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
            Ok(out)
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/fallback.rs.

/// [`::lk_agents_abi::llm::fallback::ChainObserver`] over a host `livekit.agents._bindings.FallbackListener`.
#[derive(Clone)]
pub struct ChainObserverProxy {
    host: crate::py_objects::HostObject,
    /// The host's running loop and a copy of its context, captured when it was taken;
    /// none when taken with no running loop: each call then runs in its driving operation's.
    context: ::std::option::Option<::lk_agents_abi::utils::host_ref::HostRef>,
    /// The `notify` calls, delivered in order.
    notifier: crate::py_calls::Notifier,
}

impl ChainObserverProxy {
    /// The events of `obj`, which they do not keep alive.
    pub fn weak(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::fallback::ChainObserver>> {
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
        Ok(ChainObserverProxy { host, context, notifier: ::std::default::Default::default() })
    }
}

impl ::lk_agents_abi::llm::fallback::ChainObserver for ChainObserverProxy {
    fn availability_changed(&self, ev: ::lk_agents_abi::llm::fallback::AvailabilityChanged) {
        if self.host.gone() {
            return;
        }
        let host = ::std::clone::Clone::clone(&self.host);
        let ev_arg = ev;
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "ChainObserver._core_availability_changed",
            &crate::py_calls::calling_context(&self.context),
            &[],
            false,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [crate::generated::records::llm_fallback::availability_changed_to_py(
                        py, ev_arg,
                    )?];
                Ok((
                    host.bind(py)?.getattr("_core_availability_changed")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
    }

    fn all_unavailable(&self) {
        if self.host.gone() {
            return;
        }
        let host = ::std::clone::Clone::clone(&self.host);
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "ChainObserver._core_all_unavailable",
            &crate::py_calls::calling_context(&self.context),
            &[],
            false,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_all_unavailable")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
    }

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
                log::warn!(target: ::lk_agents_abi::LOG_TARGET, (::lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "ChainObserver._core_failed failed");
                return;
            }
        };
        let recoverable_arg = recoverable;
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "ChainObserver._core_failed",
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

// Declared in rust/crates/lk-agents-abi/src/llm/mcp.rs.

/// [`::lk_agents_abi::llm::mcp::McpProgress`] over a host `livekit.agents.voice.events.RunContext`.
#[derive(Clone)]
pub struct McpProgressProxy {
    host: crate::py_objects::HostObject,
}

impl McpProgressProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::mcp::McpProgress>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::mcp::McpProgress>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::mcp::McpProgress>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::mcp::McpProgress>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::llm::mcp::McpProgress>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::llm::mcp::McpProgress>(obj)?.is_some() {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `McpProgress` is shared, never handed over to be owned",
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
        let _ = context;
        Ok(McpProgressProxy { host })
    }
}

impl ::lk_agents_abi::llm::mcp::McpProgress for McpProgressProxy {
    fn update<'a>(
        &'a self,
        cx: &::lk_agents_abi::telemetry::Cx,
        invocation: &::lk_agents_abi::invoke::CallContext,
        message: &str,
    ) -> ::lk_agents_abi::BoxFuture<'a, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let message_arg = message.to_owned();
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "McpProgress.update",
            invocation,
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [::pyo3::IntoPyObjectExt::into_bound_py_any(message_arg, py)?];
                Ok((
                    host.bind(py)?.getattr("update")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/mcp.rs.

/// [`::lk_agents_abi::llm::mcp::McpToolsetHost`] over a host `livekit.agents.llm.mcp.MCPToolset`.
#[derive(Clone)]
pub struct McpToolsetHostProxy {
    host: crate::py_objects::HostObject,
}

impl McpToolsetHostProxy {
    /// A registered native class as itself, any other host object behind this proxy, held weakly.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::mcp::McpToolsetHost>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::mcp::McpToolsetHost>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, false)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::mcp::McpToolsetHost>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::mcp::McpToolsetHost>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::llm::mcp::McpToolsetHost>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::llm::mcp::McpToolsetHost>(obj)?
            .is_some()
        {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `McpToolsetHost` is shared, never handed over to be owned",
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
        let _ = context;
        Ok(McpToolsetHostProxy { host })
    }
}

impl ::lk_agents_abi::llm::mcp::McpToolsetHost for McpToolsetHostProxy {
    fn list<'a>(
        &'a self,
        cx: &::lk_agents_abi::telemetry::Cx,
        context: &::lk_agents_abi::invoke::CallContext,
        cancel: ::std::sync::Arc<dyn ::lk_agents_abi::invoke::Cancellation>,
    ) -> ::lk_agents_abi::BoxFuture<'a, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let started = ::lk_agents_runtime::host::call_cancellable(
            &crate::py_calls::Entry,
            "McpToolsetHost._core_list",
            context,
            &[],
            cx,
            cancel,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_list")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn close_idle<'a>(
        &'a self,
        cx: &::lk_agents_abi::telemetry::Cx,
        context: &::lk_agents_abi::invoke::CallContext,
    ) -> ::lk_agents_abi::BoxFuture<'a, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "McpToolsetHost._core_close_idle",
            context,
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_close_idle")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/realtime.rs.

/// [`::lk_agents_abi::llm::realtime::HostRealtime`] over a host `livekit.agents.llm.realtime.RealtimeModel`.
#[derive(Clone)]
pub struct HostRealtimeProxy {
    host: crate::py_objects::HostObject,
    /// The host's running loop and a copy of its context, captured when it was taken;
    /// none when taken with no running loop: each call then runs in its driving operation's.
    context: ::std::option::Option<::lk_agents_abi::utils::host_ref::HostRef>,
    instance_id: ::std::option::Option<usize>,
    label: ::std::string::String,
    capabilities: ::lk_agents_abi::llm::realtime::RealtimeCapabilities,
}

impl HostRealtimeProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::realtime::HostRealtime>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::realtime::HostRealtime>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::realtime::HostRealtime>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::realtime::HostRealtime>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::llm::realtime::HostRealtime>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::llm::realtime::HostRealtime>(obj)?
            .is_some()
        {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `HostRealtime` is shared, never handed over to be owned",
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
        let instance_id = {
            let v = crate::py_calls::read(obj, "_core_instance_id")?;
            if v.is_none() {
                Ok(None)
            } else {
                (crate::py_values::number_from_py::<usize>(
                    v.as_any(),
                    "HostRealtime._core_instance_id",
                ))
                .map(Some)
            }?
        };
        let label = {
            let v = crate::py_calls::read(obj, "_core_label")?;
            v.extract::<::std::string::String>()?
        };
        let capabilities = {
            let v = crate::py_calls::read(obj, "_core_capabilities")?;
            crate::generated::records::realtime::realtime_capabilities_from_py(v.as_any())?
        };
        Ok(HostRealtimeProxy { host, context, instance_id, label, capabilities })
    }
}

impl ::lk_agents_abi::llm::realtime::HostRealtime for HostRealtimeProxy {
    fn instance_id(&self) -> ::std::option::Option<usize> {
        ::std::clone::Clone::clone(&self.instance_id)
    }

    fn label(&self) -> ::std::string::String {
        ::std::clone::Clone::clone(&self.label)
    }

    fn capabilities(&self) -> ::lk_agents_abi::llm::realtime::RealtimeCapabilities {
        ::std::clone::Clone::clone(&self.capabilities)
    }

    fn read_id(
        &self,
    ) -> ::std::result::Result<::lk_agents_abi::ProviderId, ::lk_agents_abi::errors::HostError>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_id")?,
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
            let out = (context
                .as_ref()
                .map(|context| out.returned_context(py, context))
                .transpose()
                .and_then(|context| {
                    crate::py_calls::returning(context, || {
                        crate::generated::records::types::provider_id_from_py(o.as_any())
                    })
                }))
            .map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(out)
        })
    }

    fn session(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        turn_detection_disabled: bool,
        tools: ::std::option::Option<::lk_agents_abi::HostRef>,
    ) -> ::lk_agents_abi::BoxFuture<
        '_,
        ::std::result::Result<
            ::std::sync::Arc<dyn ::lk_agents_abi::llm::realtime::HostRealtimeSession>,
            ::lk_agents_abi::errors::ProviderError,
        >,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let turn_detection_disabled_arg = turn_detection_disabled;
        let tools_arg = tools;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "HostRealtime._core_session",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] = [
                    ::pyo3::IntoPyObjectExt::into_bound_py_any(turn_detection_disabled_arg, py)?,
                    match tools_arg {
                        None => py.None().into_bound(py),
                        Some(x) => crate::py_objects::object_ref_to_py(py, x)?,
                    },
                ];
                Ok((
                    host.bind(py)?.getattr("_core_session")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let Some(context) = context.as_ref() else {
                    return Err(<::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &::pyo3::exceptions::PyRuntimeError::new_err("HostRealtime._core_session: the call captured no host context")));
                };
                let context = &out.returned_context(py, context).map_err(|e| <::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                let o = out.value.bind(py);
                let out = (super::llm::HostRealtimeSessionProxy::in_context(o.as_any(), context)).map_err(|e| <::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/realtime.rs.

/// [`::lk_agents_abi::llm::realtime::HostRealtimeSession`] over a host `livekit.agents.llm.realtime.RealtimeSession`.
#[derive(Clone)]
pub struct HostRealtimeSessionProxy {
    host: crate::py_objects::HostObject,
    /// The host's running loop and a copy of its context, captured when it was taken;
    /// none when taken with no running loop: each call then runs in its driving operation's.
    context: ::std::option::Option<::lk_agents_abi::utils::host_ref::HostRef>,
    /// The `notify` calls, delivered in order.
    notifier: crate::py_calls::Notifier,
}

impl HostRealtimeSessionProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::realtime::HostRealtimeSession>> {
        if let Some(native) = crate::py_objects::native::<
            dyn ::lk_agents_abi::llm::realtime::HostRealtimeSession,
        >(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::realtime::HostRealtimeSession>> {
        if let Some(native) = crate::py_objects::native::<
            dyn ::lk_agents_abi::llm::realtime::HostRealtimeSession,
        >(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::llm::realtime::HostRealtimeSession>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::llm::realtime::HostRealtimeSession>(
            obj,
        )?
        .is_some()
        {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `HostRealtimeSession` is shared, never handed over to be owned",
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
        Ok(HostRealtimeSessionProxy { host, context, notifier: ::std::default::Default::default() })
    }
}

impl ::lk_agents_abi::llm::realtime::HostRealtimeSession for HostRealtimeSessionProxy {
    fn send(&self, cmd: ::lk_agents_abi::RealtimeCommand) {
        if self.host.gone() {
            return;
        }
        let host = ::std::clone::Clone::clone(&self.host);
        let cmd_arg = cmd;
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "HostRealtimeSession._core_send",
            &crate::py_calls::calling_context(&self.context),
            &[],
            false,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [crate::generated::records::realtime_wire::realtime_command_to_py(
                        py, cmd_arg,
                    )?];
                Ok((
                    host.bind(py)?.getattr("_core_send")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
    }

    fn update_instructions(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        instructions: ::std::string::String,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let instructions_arg = instructions;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "HostRealtimeSession._core_update_instructions",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [::pyo3::IntoPyObjectExt::into_bound_py_any(instructions_arg, py)?];
                Ok((
                    host.bind(py)?.getattr("_core_update_instructions")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn update_chat_ctx(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        items: ::std::vec::Vec<::lk_agents_abi::ChatItem>,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let items_arg = items;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "HostRealtimeSession._core_update_chat_ctx",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] = [::pyo3::types::PyList::new(
                    py,
                    items_arg
                        .into_iter()
                        .map(|x| crate::generated::records::chat_items::chat_item_to_py(py, x))
                        .collect::<PyResult<Vec<_>>>()?,
                )?
                .into_any()];
                Ok((
                    host.bind(py)?.getattr("_core_update_chat_ctx")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn push_item(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        item: ::lk_agents_abi::ChatItem,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let item_arg = item;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "HostRealtimeSession._core_push_item",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [crate::generated::records::chat_items::chat_item_to_py(py, item_arg)?];
                Ok((
                    host.bind(py)?.getattr("_core_push_item")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn update_tools(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        names: ::std::vec::Vec<::std::string::String>,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let names_arg = names;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "HostRealtimeSession._core_update_tools",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [::pyo3::IntoPyObjectExt::into_bound_py_any(names_arg, py)?];
                Ok((
                    host.bind(py)?.getattr("_core_update_tools")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn request(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        cmd: ::lk_agents_abi::RealtimeCommand,
    ) -> ::lk_agents_abi::BoxFuture<
        '_,
        ::std::result::Result<
            ::lk_agents_abi::HostRef,
            ::lk_agents_abi::llm::realtime::RealtimeError,
        >,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let cmd_arg = cmd;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "HostRealtimeSession._core_request",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [crate::generated::records::realtime_wire::realtime_command_to_py(
                        py, cmd_arg,
                    )?];
                Ok((
                    host.bind(py)?.getattr("_core_request")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::llm::realtime::RealtimeError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let out = (context.as_ref().map(|context| out.returned_context(py, context)).transpose().and_then(|context| crate::py_calls::returning(context, || crate::py_objects::object_ref_from_py(o.as_any())))).map_err(|e| <::lk_agents_abi::llm::realtime::RealtimeError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }

    fn generation(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        request: ::lk_agents_abi::HostRef,
    ) -> ::lk_agents_abi::BoxFuture<
        '_,
        ::std::result::Result<
            ::lk_agents_abi::HostRef,
            ::lk_agents_abi::llm::realtime::RealtimeError,
        >,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let request_arg = request;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "HostRealtimeSession._core_generation",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [crate::py_objects::object_ref_to_py(py, request_arg)?];
                Ok((
                    host.bind(py)?.getattr("_core_generation")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::llm::realtime::RealtimeError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let out = (context.as_ref().map(|context| out.returned_context(py, context)).transpose().and_then(|context| crate::py_calls::returning(context, || crate::py_objects::object_ref_from_py(o.as_any())))).map_err(|e| <::lk_agents_abi::llm::realtime::RealtimeError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }

    fn cancel(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        request: ::lk_agents_abi::HostRef,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let request_arg = request;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "HostRealtimeSession._core_cancel",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] =
                    [crate::py_objects::object_ref_to_py(py, request_arg)?];
                Ok((
                    host.bind(py)?.getattr("_core_cancel")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn drain(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        generation: ::lk_agents_abi::HostRef,
        req_id: ::std::option::Option<::std::string::String>,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let generation_arg = generation;
        let req_id_arg = req_id;
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "HostRealtimeSession._core_drain",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] = [
                    crate::py_objects::object_ref_to_py(py, generation_arg)?,
                    ::pyo3::IntoPyObjectExt::into_bound_py_any(req_id_arg, py)?,
                ];
                Ok((
                    host.bind(py)?.getattr("_core_drain")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn next_event(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
    ) -> ::lk_agents_abi::BoxFuture<
        '_,
        ::std::result::Result<
            ::std::option::Option<::lk_agents_abi::llm::realtime::Event>,
            ::lk_agents_abi::errors::HostError,
        >,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "HostRealtimeSession._core_next_event",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_next_event")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let out = (context.as_ref().map(|context| out.returned_context(py, context)).transpose().and_then(|context| crate::py_calls::returning(context, || if o.is_none() { Ok(None) } else { (crate::generated::records::realtime_wire::event_from_py(o.as_any())).map(Some) }))).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }

    fn aclose(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "HostRealtimeSession._core_aclose",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_aclose")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/llm.rs.

/// [`::lk_agents_abi::Llm`] over a host `livekit.agents.llm.LLM`.
#[derive(Clone)]
pub struct LlmProxy {
    host: crate::py_objects::HostObject,
    /// The host's running loop and a copy of its context, captured when it was taken;
    /// none when taken with no running loop: each call then runs in its driving operation's.
    context: ::std::option::Option<::lk_agents_abi::utils::host_ref::HostRef>,
    /// The `notify` calls, delivered in order.
    notifier: crate::py_calls::Notifier,
    instance_id: ::std::option::Option<usize>,
    label: ::std::string::String,
    retries_itself: bool,
    conn_options: ::std::option::Option<::lk_agents_abi::ApiConnectOptions>,
    /// Appended to every awaited call once bound.
    conn: ::std::option::Option<::lk_agents_abi::ApiConnectOptions>,
}

impl LlmProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::Llm>> {
        if let Some(native) = crate::py_objects::native::<dyn ::lk_agents_abi::Llm>(obj)? {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::Llm>> {
        if let Some(native) = crate::py_objects::native::<dyn ::lk_agents_abi::Llm>(obj)? {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(obj: &Bound<'_, PyAny>) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::Llm>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::Llm>(obj)?.is_some() {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `Llm` is shared, never handed over to be owned",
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
        let instance_id = {
            let v = crate::py_calls::read(obj, "_core_instance_id")?;
            if v.is_none() {
                Ok(None)
            } else {
                (crate::py_values::number_from_py::<usize>(v.as_any(), "Llm._core_instance_id"))
                    .map(Some)
            }?
        };
        let label = {
            let v = crate::py_calls::read(obj, "_core_label")?;
            v.extract::<::std::string::String>()?
        };
        let retries_itself = {
            let v = crate::py_calls::read(obj, "_core_retries_itself")?;
            v.extract::<bool>()?
        };
        let conn_options = {
            let v = crate::py_calls::read(obj, "_core_conn_options")?;
            if v.is_none() {
                Ok(None)
            } else {
                (crate::generated::records::connect::api_connect_options_from_py(v.as_any()))
                    .map(Some)
            }?
        };
        Ok(LlmProxy {
            host,
            context,
            notifier: ::std::default::Default::default(),
            instance_id,
            label,
            retries_itself,
            conn_options,
            conn: None,
        })
    }
}

impl ::lk_agents_abi::Llm for LlmProxy {
    fn instance_id(&self) -> ::std::option::Option<usize> {
        ::std::clone::Clone::clone(&self.instance_id)
    }

    fn label(&self) -> ::std::string::String {
        ::std::clone::Clone::clone(&self.label)
    }

    fn read_model(
        &self,
    ) -> ::std::result::Result<::std::string::String, ::lk_agents_abi::errors::HostError> {
        let host = ::std::clone::Clone::clone(&self.host);
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_model")?,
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
            let out = (o.extract::<::std::string::String>()).map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(out)
        })
    }

    fn read_id(
        &self,
    ) -> ::std::result::Result<::lk_agents_abi::ProviderId, ::lk_agents_abi::errors::HostError>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_id")?,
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
            let out = (context
                .as_ref()
                .map(|context| out.returned_context(py, context))
                .transpose()
                .and_then(|context| {
                    crate::py_calls::returning(context, || {
                        crate::generated::records::types::provider_id_from_py(o.as_any())
                    })
                }))
            .map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(out)
        })
    }

    fn prewarm(&self, _cx: &::lk_agents_abi::telemetry::Cx) {
        if self.host.gone() {
            return;
        }
        let host = ::std::clone::Clone::clone(&self.host);
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "Llm._core_prewarm",
            &crate::py_calls::calling_context(&self.context),
            &[],
            false,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("_core_prewarm")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
    }

    fn retries_itself(&self) -> bool {
        ::std::clone::Clone::clone(&self.retries_itself)
    }

    fn with_conn_options(
        &self,
        conn: &::lk_agents_abi::ApiConnectOptions,
    ) -> ::std::option::Option<::std::sync::Arc<dyn ::lk_agents_abi::Llm>> {
        Some(::std::sync::Arc::new(Self {
            conn: Some(::std::clone::Clone::clone(conn)),
            conn_options: Some(::std::clone::Clone::clone(conn)),
            ..::std::clone::Clone::clone(self)
        }))
    }

    fn conn_options(&self) -> ::std::option::Option<::lk_agents_abi::ApiConnectOptions> {
        ::std::clone::Clone::clone(&self.conn_options)
    }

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
                log::warn!(target: ::lk_agents_abi::LOG_TARGET, (::lk_agents_abi::telemetry::spans::common::log_keys::ERROR):% = error; "Llm._core_failed failed");
                return;
            }
        };
        let recoverable_arg = recoverable;
        ::lk_agents_runtime::host::notify(
            &self.notifier,
            "Llm._core_failed",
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

    fn chat<'a>(
        &'a self,
        cx: &::lk_agents_abi::telemetry::Cx,
        req: &::lk_agents_abi::ChatRequest,
    ) -> ::lk_agents_abi::BoxFuture<
        'a,
        ::std::result::Result<
            ::std::boxed::Box<dyn ::lk_agents_abi::ProviderStream<::lk_agents_abi::LlmChunk>>,
            ::lk_agents_abi::errors::ProviderError,
        >,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let req_arg = ::std::clone::Clone::clone(req);
        let bound = ::std::clone::Clone::clone(&self.conn);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_streams::StreamCall,
            "Llm._core_chat",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 1] = [::pyo3::Bound::new(
                    py,
                    crate::generated::llm::ChatRequest(::std::sync::Arc::new(req_arg)),
                )?
                .into_any()];
                let mut args = args.to_vec();
                if let Some(bound) = bound {
                    args.push(crate::generated::records::connect::api_connect_options_to_py(
                        py, bound,
                    )?);
                }
                Ok((
                    host.bind(py)?.getattr("_core_chat")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        let context = ::lk_agents_abi::agent::HostContext::host_context(
            &crate::py_calls::calling_context(&self.context),
        )
        .cloned();
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let Some(context) = context.as_ref() else {
                    return Err(<::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &::pyo3::exceptions::PyRuntimeError::new_err("Llm._core_chat: the call captured no host context")));
                };
                let context = &out.returned_context(py, context).map_err(|e| <::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                let o = out.value.bind(py);
                let out = (crate::py_streams::HostStream::open(py, o, context, |o| crate::generated::records::llm::chat_chunk_from_py(o.as_any()), ::lk_agents_runtime::process::host_clock()).map(|s| ::std::boxed::Box::new(s) as ::std::boxed::Box<dyn ::lk_agents_abi::ProviderStream<::lk_agents_abi::LlmChunk>>)).map_err(|e| <::lk_agents_abi::errors::ProviderError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(out)
            })
        })
    }
}

// Declared in rust/crates/lk-agents-abi/src/llm/toolsets.rs.

/// [`::lk_agents_abi::llm::toolsets::ToolsetHooks`] over a host `livekit.agents.llm.Toolset`.
#[derive(Clone)]
pub struct ToolsetHooksProxy {
    host: crate::py_objects::HostObject,
    /// The host's running loop and a copy of its context, captured when it was taken;
    /// none when taken with no running loop: each call then runs in its driving operation's.
    context: ::std::option::Option<::lk_agents_abi::utils::host_ref::HostRef>,
    lifetime: ::std::sync::Arc<dyn ::lk_agents_abi::llm::toolsets::Lifetime>,
}

impl ToolsetHooksProxy {
    /// A registered native class as itself, any other host object behind this proxy.
    pub fn from_host(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::toolsets::ToolsetHooks>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::toolsets::ToolsetHooks>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, None, true)?))
    }

    /// A host object a call returned, owned, its calls run in a copy of the context that call ran in.
    pub fn in_context(
        obj: &Bound<'_, PyAny>,
        context: &::lk_agents_abi::utils::host_ref::HostRef,
    ) -> PyResult<::std::sync::Arc<dyn ::lk_agents_abi::llm::toolsets::ToolsetHooks>> {
        if let Some(native) =
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::toolsets::ToolsetHooks>(obj)?
        {
            return Ok(native);
        }
        Ok(::std::sync::Arc::new(Self::take(obj, Some(context), true)?))
    }

    /// A host object the core owns (`Box<dyn ..>`), always behind this proxy.
    pub fn owned(
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<::std::boxed::Box<dyn ::lk_agents_abi::llm::toolsets::ToolsetHooks>> {
        if crate::py_objects::native::<dyn ::lk_agents_abi::llm::toolsets::ToolsetHooks>(obj)?
            .is_some()
        {
            return Err(::pyo3::exceptions::PyTypeError::new_err(
                "a native `ToolsetHooks` is shared, never handed over to be owned",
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
        let lifetime = {
            let v = obj.getattr("_lifetime")?;
            crate::py_objects::native::<dyn ::lk_agents_abi::llm::toolsets::Lifetime>(v.as_any())
                .and_then(|native| {
                    native.ok_or_else(|| {
                        ::pyo3::exceptions::PyTypeError::new_err(concat!(
                            "ToolsetHooks._lifetime",
                            ": expected a native toolset lifetime"
                        ))
                    })
                })?
        };
        Ok(ToolsetHooksProxy { host, context, lifetime })
    }
}

impl ::lk_agents_abi::llm::toolsets::ToolsetHooks for ToolsetHooksProxy {
    fn lifetime(&self) -> &::std::sync::Arc<dyn ::lk_agents_abi::llm::toolsets::Lifetime> {
        &self.lifetime
    }

    fn setup(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
        cancel: ::std::sync::Arc<dyn ::lk_agents_abi::invoke::Cancellation>,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let started = ::lk_agents_runtime::host::call_cancellable(
            &crate::py_calls::Entry,
            "ToolsetHooks.setup",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            cancel,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((host.bind(py)?.getattr("setup")?, ::pyo3::types::PyTuple::new(py, args)?, None))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn close(
        &self,
        cx: &::lk_agents_abi::telemetry::Cx,
    ) -> ::lk_agents_abi::BoxFuture<'_, ::std::result::Result<(), ::lk_agents_abi::errors::HostError>>
    {
        let host = ::std::clone::Clone::clone(&self.host);
        let started = ::lk_agents_runtime::host::call(
            &crate::py_calls::Entry,
            "ToolsetHooks.aclose",
            &crate::py_calls::calling_context(&self.context),
            &[],
            cx,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 0] = [];
                Ok((
                    host.bind(py)?.getattr("aclose")?,
                    ::pyo3::types::PyTuple::new(py, args)?,
                    None,
                ))
            }),
        );
        ::std::boxed::Box::pin(async move {
            let out = started.await;
            ::pyo3::Python::attach(|py| {
                let out = match out {
                    Ok(out) => out,
                    Err(e) => {
                        return Err(<::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e));
                    }
                };
                let o = out.value.bind(py);
                let () = ({ let _ = o; ::pyo3::PyResult::Ok(()) }).map_err(|e| <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(py, &e))?;
                Ok(())
            })
        })
    }

    fn children(
        &self,
    ) -> ::std::result::Result<
        ::std::option::Option<::std::sync::Arc<dyn ::lk_agents_abi::llm::toolsets::LeaseGroup>>,
        ::lk_agents_abi::errors::HostError,
    > {
        let host = ::std::clone::Clone::clone(&self.host);
        let out = ::lk_agents_runtime::host::call_now(
            &crate::py_calls::Entry,
            ::std::boxed::Box::new(move |py| {
                let args: [::pyo3::Bound<'_, ::pyo3::PyAny>; 2] =
                    [host.bind(py)?, ::pyo3::types::PyString::new(py, "_children").into_any()];
                Ok((
                    py.import("builtins")?.getattr("getattr")?,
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
            let out = (if o.is_none() {
                Ok(None)
            } else {
                (crate::py_objects::native::<dyn ::lk_agents_abi::llm::toolsets::LeaseGroup>(
                    o.as_any(),
                )
                .and_then(|native| {
                    native.ok_or_else(|| {
                        ::pyo3::exceptions::PyTypeError::new_err(concat!(
                            "ToolsetHooks._children",
                            ": expected a native toolset lease group"
                        ))
                    })
                }))
                .map(Some)
            })
            .map_err(|e| {
                <::lk_agents_abi::errors::HostError as crate::py_errors::FromHostErr>::from_host(
                    py, &e,
                )
            })?;
            Ok(out)
        })
    }
}

impl crate::py_errors::HostException for ::lk_agents_abi::llm::chat_context::RemoteError {
    fn to_py_err(&self) -> ::pyo3::PyErr {
        ::pyo3::exceptions::PyValueError::new_err(::std::string::ToString::to_string(self))
    }
}

impl crate::py_errors::HostException for ::lk_agents_abi::llm::mcp::McpError {
    fn to_py_err(&self) -> ::pyo3::PyErr {
        match self {
            Self::Unavailable => crate::py_errors::host_exception(
                "livekit.agents.llm.tool_context",
                "ToolError",
                ::std::string::ToString::to_string(self),
            ),
            Self::EmptyResult(..) => crate::py_errors::host_exception(
                "livekit.agents.llm.tool_context",
                "ToolError",
                ::std::string::ToString::to_string(self),
            ),
            Self::ToolFailed(..) => crate::py_errors::host_exception(
                "livekit.agents.llm.tool_context",
                "ToolError",
                ::std::string::ToString::to_string(self),
            ),
            Self::InvalidTimeout(..) => {
                ::pyo3::exceptions::PyValueError::new_err(::std::string::ToString::to_string(self))
            }
            Self::Timeout { .. } => ::pyo3::exceptions::PyTimeoutError::new_err(
                ::std::string::ToString::to_string(self),
            ),
            Self::Transport(..) => ::pyo3::exceptions::PyConnectionError::new_err(
                ::std::string::ToString::to_string(self),
            ),
            Self::Host(inner) => crate::py_errors::HostException::to_py_err(inner),
            _ => ::pyo3::exceptions::PyRuntimeError::new_err(::std::string::ToString::to_string(
                self,
            )),
        }
    }
}

impl crate::py_errors::HostException for ::lk_agents_abi::llm::provider_format::StrictError {
    fn to_py_err(&self) -> ::pyo3::PyErr {
        match self {
            Self::NotAnObject { .. } => {
                ::pyo3::exceptions::PyTypeError::new_err(::std::string::ToString::to_string(self))
            }
            Self::RefUnresolvable { .. } => {
                ::pyo3::exceptions::PyKeyError::new_err(::std::string::ToString::to_string(self))
            }
            _ => {
                ::pyo3::exceptions::PyValueError::new_err(::std::string::ToString::to_string(self))
            }
        }
    }
}

impl crate::py_errors::HostException for ::lk_agents_abi::llm::realtime::RealtimeError {
    fn to_py_err(&self) -> ::pyo3::PyErr {
        ::pyo3::exceptions::PyRuntimeError::new_err(::std::string::ToString::to_string(self))
    }
}

impl crate::py_errors::HostException
    for ::lk_agents_abi::llm::realtime::RealtimeConfigurationError
{
    fn to_py_err(&self) -> ::pyo3::PyErr {
        match self {
            Self::Api(inner) => crate::py_errors::HostException::to_py_err(inner),
            Self::Host(inner) => crate::py_errors::HostException::to_py_err(inner),
            _ => {
                ::pyo3::exceptions::PyValueError::new_err(::std::string::ToString::to_string(self))
            }
        }
    }
}

impl crate::py_errors::HostException for ::lk_agents_abi::llm::schema::SchemaError {
    fn to_py_err(&self) -> ::pyo3::PyErr {
        match self {
            Self::Strict(inner) => crate::py_errors::HostException::to_py_err(inner),
            Self::NotAnObject { .. } => {
                ::pyo3::exceptions::PyTypeError::new_err(::std::string::ToString::to_string(self))
            }
            Self::RefUnresolvable { .. } => {
                ::pyo3::exceptions::PyKeyError::new_err(::std::string::ToString::to_string(self))
            }
            _ => {
                ::pyo3::exceptions::PyValueError::new_err(::std::string::ToString::to_string(self))
            }
        }
    }
}

impl crate::py_errors::HostException for ::lk_agents_abi::ToDictError {
    fn to_py_err(&self) -> ::pyo3::PyErr {
        ::pyo3::exceptions::PyValueError::new_err(::std::string::ToString::to_string(self))
    }
}

impl crate::py_errors::HostException for ::lk_agents_abi::llm::types::DuplicateToolName {
    fn to_py_err(&self) -> ::pyo3::PyErr {
        ::pyo3::exceptions::PyValueError::new_err(::std::string::ToString::to_string(self))
    }
}
