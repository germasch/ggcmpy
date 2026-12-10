#pragma once

#include <openggcm/tracing/particle.hxx>

#include <cstddef>
#include <exception>
#include <vector>

namespace openggcm
{
namespace tracing
{

// Call f(n, snapshots) for n = 0 .. count - 1, over the particles in parallel
// if built with OpenMP (number of threads: OMP_NUM_THREADS). Each n has its own
// snapshot buffer, and the buffers are returned joined in the order of n, so
// the result does not depend on the number of threads. f must write only what
// belongs to n. If calls throw, one of the exceptions is rethrown at the end.
template <typename F> particles for_each_particle(std::size_t count, const F &f)
{
  std::vector<particles> snapshots(count);
  std::exception_ptr error;
#ifdef _OPENMP
// dynamic: the cost differs a lot from particle to particle
#pragma omp parallel for schedule(dynamic) if (count > 1)
#endif
  for (std::size_t n = 0; n < count; ++n)
  {
    try
    {
      f(n, snapshots[n]);
    }
    catch (...)
    {
#ifdef _OPENMP
#pragma omp critical
#endif
      error = std::current_exception();
    }
  }
  if (error)
  {
    std::rethrow_exception(error);
  }

  particles all;
  for (auto &s : snapshots)
  {
    all.append(s);
    s = particles();
  }
  return all;
}

} // namespace tracing
} // namespace openggcm
