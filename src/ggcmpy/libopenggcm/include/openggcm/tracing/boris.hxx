
#pragma once

#include <openggcm/constants.hxx>
#include <openggcm/emfields.hxx>
#include <openggcm/tracing/events.hxx>
#include <openggcm/tracing/particle.hxx>

#include <functional>
#include <string>

namespace openggcm
{

namespace tracing
{

class boris
{
public:
  boris(const emfields &emfields, double q, double m, double scale_B = 1.0,
        double scale_E = 1.0, double scale_r = 1.0)
      : emfields_(emfields), q_(q), m_(m), scale_B_(scale_B), scale_E_(scale_E),
        scale_r_(scale_r)
  {
  }

  std::string repr() const
  {
    return "boris(emfields=" + emfields_.get().repr() + ")";
  }

  void push_x(double3 &x, double3 &u, double dt) const
  {
    double inv_gamma = 1. / std::sqrt(1.0 + norm2(u));
    x += (dt / scale_r_) * u * inv_gamma * constants::c;
  }

  // t is the time at which the fields are evaluated (mid-step for the push)
  void push_u(double t, double3 &x, double3 &u, double dt) const
  {
    auto E = scale_E_ * emfields_.get().E(t, x);
    auto B = scale_B_ * emfields_.get().B(t, x);

    double dq = 0.5 * (q_ / m_) * dt;
    // Half acceleration due to electric field
    double3 um = u + dq * E / constants::c;

    // Rotation due to magnetic field
    double root = dq / sqrt(1. + sqr(um[0]) + sqr(um[1]) + sqr(um[2]));
    double3 tau = root * B;
    double tau_norm = 1. / (1. + sqr(tau[0]) + sqr(tau[1]) + sqr(tau[2]));
    double3 up;
    up[0] = ((1. + sqr(tau[0]) - sqr(tau[1]) - sqr(tau[2])) * um[0] +
             (2. * tau[0] * tau[1] + 2. * tau[2]) * um[1] +
             (2. * tau[0] * tau[2] - 2. * tau[1]) * um[2]) *
            tau_norm;
    up[1] = ((2. * tau[0] * tau[1] - 2. * tau[2]) * um[0] +
             (1. - sqr(tau[0]) + sqr(tau[1]) - sqr(tau[2])) * um[1] +
             (2. * tau[1] * tau[2] + 2. * tau[0]) * um[2]) *
            tau_norm;
    up[2] = ((2. * tau[0] * tau[2] + 2. * tau[1]) * um[0] +
             (2. * tau[1] * tau[2] - 2. * tau[0]) * um[1] +
             (1. - sqr(tau[0]) - sqr(tau[1]) + sqr(tau[2])) * um[2]) *
            tau_norm;

    u = up + dq * E / constants::c;
  }

  particles push(particles &prts, std::optional<double> t_final,
                 std::optional<int> max_steps, std::optional<double> dt_max,
                 double dt_max_gyro, std::optional<int> snapshot_interval_steps,
                 bool snapshot_on_equator_crossing,
                 const std::vector<std::unique_ptr<event>> &events = {}) const
  {
    double qprime = 0.5 * q_ / m_;

    if (!t_final.has_value() && !max_steps.has_value())
    {
      throw std::runtime_error(
          "boris::push: either t_final or max_steps must be specified");
    }

    particles snapshots = particles();
    for (int n = 0; n < prts.size(); ++n)
    {
      int step = 0;
      double t = prts.t(n);
      double3 x = prts.r(n);
      double3 u = prts.u(n);
      state_type s = prts.state(n);
      state_type code = first_event(events, t, x);
      if (is_terminal(code))
      {
        prts.state(n) = code;
        continue;
      }
      while (true)
      {
        if (snapshot_interval_steps.has_value() &&
            step % snapshot_interval_steps.value() == 0)
        {
          snapshots.push_back(prts.id(n), t, x, u,
                              snapshot_state(s, state_type::SNAPSHOT_INTERVAL));
        }

        double3 x_prev = x, u_prev = u;

        double3 B = scale_B_ * emfields_.get().B(t, x);
        double gamma = std::sqrt(1.0 + norm2(u));
        double om_c = 2.0 * std::abs(qprime) * norm(B) / gamma;
        double dt = dt_max_gyro * 2.0 * constants::pi / om_c;
        if (dt_max.has_value())
        {
          dt = std::min(dt_max.value(), dt);
        }

        if (t_final.has_value() && t >= t_final.value())
        {
          break;
        }
        if (max_steps.has_value() && step >= max_steps.value())
        {
          break;
        }

        // Take the step on copies, and commit only if it stays finite. Fields
        // are NaN outside the grid; stop at the last finite state instead.
        double3 x_new = x, u_new = u;
        push_x(x_new, u_new, .5 * dt);
        push_u(t + .5 * dt, x_new, u_new, dt);
        push_x(x_new, u_new, .5 * dt);
        auto all_finite = [](const double3 &v)
        {
          return std::isfinite(v[0]) && std::isfinite(v[1]) &&
                 std::isfinite(v[2]);
        };
        if (!all_finite(x_new) || !all_finite(u_new))
        {
          s = state_type::FIELD_INVALID;
          break;
        }
        code = first_event(events, t + dt, x_new);
        if (is_terminal(code))
        {
          s = code;
          break;
        }
        x = x_new;
        u = u_new;
        t += dt;
        step++;

        if (snapshot_on_equator_crossing &&
            (x_prev[2] * x[2] < 0.0 || x_prev[2] == 0.0))
        {
          double s1 = x[2] / (x[2] - x_prev[2]);
          double s2 = 1.0 - s1;
          snapshots.push_back(prts.id(n), (t - dt) * s1 + t * s2,
                              x_prev * s1 + x * s2, u_prev * s1 + u * s2,
                              snapshot_state(s, state_type::SNAPSHOT_EQUATOR));
        }
      }

      prts.t(n) = t;
      prts.r(n) = x;
      prts.u(n) = u;
      prts.state(n) = s;
    }

    return snapshots;
  }

private:
  std::reference_wrapper<const emfields>
      emfields_; // FIXME potential lifetime issues with nanobind
  double q_, m_;
  double scale_B_, scale_E_, scale_r_;
};

} // namespace tracing
} // namespace openggcm
