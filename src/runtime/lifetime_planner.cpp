#include "r9700/lifetime_planner.hpp"

namespace r9700 {

LifetimePlanResult plan_tensor_lifetimes(
    const std::vector<TensorLifetimeReq>& reqs,
    uintptr_t /*base_addr*/,
    size_t /*gl2_color_threshold*/)
{
    LifetimePlanResult res{};
    res.ok = reqs.empty();
    return res;
}

bool validate_lifetime_plan(
    const std::vector<TensorLifetimeReq>& reqs,
    const LifetimePlanResult& plan)
{
    return plan.ok && reqs.size() == plan.placements.size();
}

} // namespace r9700
