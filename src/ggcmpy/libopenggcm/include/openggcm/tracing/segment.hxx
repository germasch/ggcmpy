#pragma once

#include <openggcm/util.hxx>

#include <functional>

namespace openggcm
{
namespace tracing
{

// Why the advance of one particle by boris or gca returned.
enum class exit_reason
{
  // t_final (or max_steps) reached
  finished,
  // the particle stopped, with the reason in its state
  terminal,
  // the caller asked to be told when it is time to switch between particles and
  // guiding centers (see handoff_check, and gca's handoff_on_violation); the
  // state is the last valid one, with no reason set
  handoff
};

// Asked by boris every so many steps: true if the particle at (t, r, u) is
// better followed as a guiding center
using handoff_check =
    std::function<bool(double t, const double3 &r, const double3 &u)>;

} // namespace tracing
} // namespace openggcm
