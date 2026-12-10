#pragma once

// Guiding-center integrator, the C++ counterpart of
// ggcmpy.tracing.integrator.gc_integrator, which has the equations and the
// units: the rows are guiding centers, r = x_gc (units of scale_r), u = (u_par,
// mu, phi) with u_par = gamma v_par / c, mu in units of m c^2 / scale_B and the
// gyrophase phi, and the GCA bit of the state set. Internally the state is SI,
// y = (x_gc, u_par, mu, phi) with u_par = gamma v_par in m/s and mu in J/T.
//
// Differences from the Python integrator, which follow boris:
//  - the conditions (field invalid, GCA violated, events) are checked at the
//  end
//    of each step. A particle that fails one stops at the last step before it,
//    with the state as its reason, and the equator crossings are interpolated
//    in the step with the dense output of the solver;
//  - snapshots are every so many steps.

#include <openggcm/constants.hxx>
#include <openggcm/emfields.hxx>
#include <openggcm/tracing/events.hxx>
#include <openggcm/tracing/parallel.hxx>
#include <openggcm/tracing/particle.hxx>
#include <openggcm/tracing/rk45.hxx>
#include <openggcm/tracing/segment.hxx>
#include <openggcm/util.hxx>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace openggcm
{
namespace tracing
{

class gca
{
public:
  using vec = std::array<double, 6>;

  gca(const emfields &emfields, double q, double m, double scale_B = 1.0,
      double scale_E = 1.0, double scale_r = 1.0)
      : emfields_(emfields), q_(q), m_(m), scale_B_(scale_B), scale_E_(scale_E),
        scale_r_(scale_r)
  {
  }

  std::string repr() const
  {
    return "gca(emfields=" + emfields_.get().repr() + ")";
  }

  // True if the guiding center (r, u) at time t satisfies the GCA conditions
  // with eps_max: valid fields, and no GCA violation
  bool accepts(double t, const double3 &r, const double3 &u,
               double eps_max) const
  {
    return is_valid(conditions(t, to_si(r, u), eps_max));
  }

  // Advance one guiding center from (t, r, u, s), where step is the number of
  // steps it has taken (for the snapshots), until t_final or a terminal
  // condition (the reason is put in s). With handoff_on_violation, a GCA
  // violation, at the start or at the end of a step, returns handoff instead,
  // with the last valid state and no reason set in s. Snapshots are appended to
  // snapshots, with the id of the particle.
  exit_reason advance(std::size_t id, double &t, double3 &r, double3 &u,
                      state_type &s, int &step, double t_final,
                      std::optional<double> dt_max,
                      std::optional<int> snapshot_interval_steps, double rtol,
                      double eps_max, bool snapshot_on_equator_crossing,
                      const std::vector<std::unique_ptr<event>> &events,
                      particles &snapshots,
                      bool handoff_on_violation = false) const
  {
    constexpr double inf = std::numeric_limits<double>::infinity();
    vec y = to_si(r, u);
    state_type code = start_code(t, y, eps_max, events);
    if (!is_valid(code))
    {
      if (handoff_on_violation && code == state_type::GCA_VIOLATED)
      {
        return exit_reason::handoff;
      }
      s = with_gca(code);
      return exit_reason::terminal;
    }

    auto rhs = [this](double t_, const vec &y_) { return this->rhs(t_, y_); };
    // the gyrophase does not feed back, so it is out of the step control
    rk45<6> solver(rhs, t, y, t_final, rtol,
                   {1e-6, 1e-6, 1e-6, 1e-6, 1e-6, inf}, dt_max.value_or(inf));
    exit_reason why = exit_reason::finished;
    while (true)
    {
      if (snapshot_interval_steps.has_value() &&
          step % snapshot_interval_steps.value() == 0)
      {
        push_row(snapshots, id, t, y,
                 snapshot_state(s, state_type::SNAPSHOT_INTERVAL));
      }
      if (solver.status() != rk45<6>::status_type::running)
      {
        break;
      }
      if (!solver.step())
      {
        s = with_gca(state_type::SOLVER_FAILED);
        why = exit_reason::terminal;
        break;
      }
      double t_new = solver.t();
      const vec &y_new = solver.y();
      code = step_code(t_new, y_new, eps_max, events);
      if (!is_valid(code))
      {
        if (handoff_on_violation && code == state_type::GCA_VIOLATED)
        {
          why = exit_reason::handoff;
        }
        else
        {
          s = with_gca(code);
          why = exit_reason::terminal;
        }
        break;
      }
      if (snapshot_on_equator_crossing && ((y[2] <= 0.0 && y_new[2] >= 0.0) ||
                                           (y[2] >= 0.0 && y_new[2] <= 0.0)))
      {
        double t_x = find_crossing(solver);
        push_row(snapshots, id, t_x, solver.interpolate(t_x),
                 snapshot_state(s, state_type::SNAPSHOT_EQUATOR));
      }
      t = t_new;
      y = y_new;
      step++;
    }
    r = to_grid_r(y);
    u = to_grid_u(y);
    return why;
  }

  // Integrate the guiding-center rows to t_final. The final states replace
  // the rows, the snapshots are returned.
  particles push(particles &gcs, double t_final, std::optional<double> dt_max,
                 std::optional<int> snapshot_interval_steps, double rtol,
                 double eps_max, bool snapshot_on_equator_crossing,
                 const std::vector<std::unique_ptr<event>> &events = {}) const
  {
    for (std::size_t n = 0; n < gcs.size(); ++n)
    {
      if (!is_gca(gcs.state(n)))
      {
        throw std::invalid_argument("gca.push: all rows must be "
                                    "guiding-center rows (GCA bit set)");
      }
    }

    auto push_one = [&](std::size_t n, particles &snapshots)
    {
      double t = gcs.t(n);
      double3 r = gcs.r(n), u = gcs.u(n);
      state_type s = gcs.state(n);
      int step = 0;
      advance(gcs.id(n), t, r, u, s, step, t_final, dt_max,
              snapshot_interval_steps, rtol, eps_max,
              snapshot_on_equator_crossing, events, snapshots);
      gcs.t(n) = t;
      gcs.r(n) = r;
      gcs.u(n) = u;
      gcs.state(n) = s;
    };
    return for_each_particle(gcs.size(), push_one);
  }

private:
  // The unit of mu in the rows, m c^2 / scale_B, in J/T
  double mu_unit() const { return m_ * sqr(constants::c) / scale_B_; }

  vec to_si(const double3 &r, const double3 &u) const
  {
    return {scale_r_ * r[0],     scale_r_ * r[1],  scale_r_ * r[2],
            constants::c * u[0], u[1] * mu_unit(), u[2]};
  }

  double3 to_grid_r(const vec &y) const
  {
    return {y[0] / scale_r_, y[1] / scale_r_, y[2] / scale_r_};
  }

  double3 to_grid_u(const vec &y) const
  {
    // the phase in (-pi, pi]
    return {y[3] / constants::c, y[4] / mu_unit(),
            std::atan2(std::sin(y[5]), std::cos(y[5]))};
  }

  void push_row(particles &out, std::size_t id, double t, const vec &y,
                state_type s) const
  {
    out.push_back(id, t, to_grid_r(y), to_grid_u(y), s);
  }

  struct fields_at
  {
    double3 B, E;
    double33 JB;
    double B_mag;
    double3 b;
  };

  // B in T, E in V/m and JB in T/m at x (m), and whether they are usable
  bool fields(double t, const double3 &x, fields_at &f) const
  {
    double3 r = x / scale_r_;
    f.B = scale_B_ * emfields_.get().B(t, r);
    f.E = scale_E_ * emfields_.get().E(t, r);
    f.JB = (scale_B_ / scale_r_) * emfields_.get().JB(t, r);
    f.B_mag = norm(f.B);
    f.b = f.B / f.B_mag;
    auto finite3 = [](const double3 &v)
    {
      return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
    };
    if (!finite3(f.B) || f.B_mag == 0.0 || !finite3(f.E))
    {
      return false;
    }
    for (int i = 0; i < 3; ++i)
    {
      for (int j = 0; j < 3; ++j)
      {
        if (!std::isfinite(f.JB(i, j)))
        {
          return false;
        }
      }
    }
    return true;
  }

  double gamma(double u_par, double mu, double B_mag) const
  {
    return std::sqrt(1.0 +
                     (sqr(u_par) + 2.0 * mu * B_mag / m_) / sqr(constants::c));
  }

  // dy/dt, and zeros where the fields are unusable
  vec rhs(double t, const vec &y) const
  {
    double3 x{y[0], y[1], y[2]};
    fields_at f;
    if (!fields(t, x, f))
    {
      return {};
    }
    double u_par = y[3], mu = y[4];
    double3 grad_B; // grad |B|_j = sum_i b_i dB_i/dx_j
    for (int j = 0; j < 3; ++j)
    {
      grad_B[j] =
          f.b[0] * f.JB(0, j) + f.b[1] * f.JB(1, j) + f.b[2] * f.JB(2, j);
    }
    double3 curlB{f.JB(2, 1) - f.JB(1, 2), f.JB(0, 2) - f.JB(2, 0),
                  f.JB(1, 0) - f.JB(0, 1)};
    double3 curlb = (curlB + cross(f.b, grad_B)) / f.B_mag;
    double gam = gamma(u_par, mu, f.B_mag);
    double v_par = u_par / gam;
    double3 B_star = f.B + (m_ * u_par / q_) * curlb;
    double3 E_star = f.E - (mu / (gam * q_)) * grad_B;
    double inv_Bpar_star = 1.0 / dot(f.b, B_star);
    double3 dx = (v_par * B_star + cross(E_star, f.b)) * inv_Bpar_star;
    double du_par = (q_ / m_) * inv_Bpar_star * dot(B_star, E_star);
    double dphi = -q_ * f.B_mag / (gam * m_);
    return {dx[0], dx[1], dx[2], du_par, 0.0, dphi};
  }

  // FIELD_INVALID if the fields are unusable at (t, y), GCA_VIOLATED if
  // |E_perp| >= c B, |dX/dt| >= c, or rho / L >= eps_max
  state_type conditions(double t, const vec &y, double eps_max) const
  {
    double3 x{y[0], y[1], y[2]};
    fields_at f;
    if (!fields(t, x, f))
    {
      return state_type::FIELD_INVALID;
    }
    double3 E_perp = f.E - dot(f.E, f.b) * f.b;
    double3 grad_B, JB_b;
    for (int j = 0; j < 3; ++j)
    {
      grad_B[j] =
          f.b[0] * f.JB(0, j) + f.b[1] * f.JB(1, j) + f.b[2] * f.JB(2, j);
      JB_b[j] = f.JB(j, 0) * f.b[0] + f.JB(j, 1) * f.b[1] + f.JB(j, 2) * f.b[2];
    }
    // curvature of the field line, (b . grad) b; its radius R_c = 1 /
    // |curvature|
    double3 curvature = (JB_b - f.b * dot(f.b, grad_B)) / f.B_mag;
    double rho = std::sqrt(2.0 * m_ * y[4] / f.B_mag) / std::abs(q_);
    // rho over the scale length of B, or of the field line's bend: eps = 1 /
    // kappa^2 with kappa^2 = R_c / rho. The bend is what a current sheet has
    // at its center, where |grad B| = 0.
    double eps = rho * std::max(norm(grad_B) / f.B_mag, norm(curvature));
    vec d = rhs(t, y);
    double3 dxdt{d[0], d[1], d[2]};
    if (constants::c * f.B_mag - norm(E_perp) < 0.0 ||
        constants::c - norm(dxdt) < 0.0 || eps_max - eps < 0.0)
    {
      return state_type::GCA_VIOLATED;
    }
    return state_type::VALID;
  }

  state_type start_code(double t, const vec &y, double eps_max,
                        const std::vector<std::unique_ptr<event>> &events) const
  {
    return step_code(t, y, eps_max, events);
  }

  state_type step_code(double t, const vec &y, double eps_max,
                       const std::vector<std::unique_ptr<event>> &events) const
  {
    state_type code = conditions(t, y, eps_max);
    if (!is_valid(code))
    {
      return code;
    }
    return first_event(events, t, to_grid_r(y));
  }

  // The time in the last step of the solver where z = 0, by bisection on the
  // dense output
  static double find_crossing(const rk45<6> &solver)
  {
    double a = solver.t_old(), b = solver.t();
    double za = solver.interpolate(a)[2];
    if (za == 0.0)
    {
      return a;
    }
    for (int i = 0; i < 100 && std::abs(b - a) > 1e-15 * std::abs(b); ++i)
    {
      double c = 0.5 * (a + b);
      double zc = solver.interpolate(c)[2];
      if ((zc < 0.0) == (za < 0.0))
      {
        a = c;
        za = zc;
      }
      else
      {
        b = c;
      }
    }
    return 0.5 * (a + b);
  }

  std::reference_wrapper<const emfields> emfields_;
  double q_, m_;
  double scale_B_, scale_E_, scale_r_;
};

} // namespace tracing
} // namespace openggcm
