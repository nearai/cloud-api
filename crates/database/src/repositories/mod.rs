// Why a few hot-path queries use `query_typed*` / `execute_typed` with explicit
// parameter types: Parse+Bind+Execute go out in one network write, so a query
// costs one round trip instead of prepare + execute, with no per-connection
// statement state. Only per-request queries on the inference hot path use it
// (API key and workspace auth, balance and spend, staking source, model
// resolve and billing lookup/write, concurrent limit, chat signatures).
// Elsewhere keep plain `query*` and do not spread this style without a measured
// round-trip cost. Each parameter type must match the column type in the migrations.

pub mod credit_allocation;
pub mod model;
pub mod model_repository_impl;
pub mod organization_limits;
pub mod organization_limits_repository_impl;
pub mod organization_usage;
pub mod retry;
pub mod usage_repository_impl;
pub mod utils;

pub use credit_allocation::CreditAllocationPolicy;
pub use model::ModelRepository;
pub use organization_limits::OrganizationLimitsRepository;
pub use organization_usage::OrganizationUsageRepository;
