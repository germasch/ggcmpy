#pragma once

// Conversion between particle rows and guiding-center rows, in both directions.
// The same definitions as ggcmpy/tracing/guiding_center.py, which has the
// details: the two conversions are exact inverses of each other, up to the
// tolerance of a fixed point iteration.
//
// A guiding-center row is stored in `particles` as r = x_gc, u = (u_par, mu,
// phi), with the GCA bit of the state set. mu is in units of m c^2 / scale_B,
// and phi in (-pi, pi].

#include <openggcm/constants.hxx>
#include <openggcm/emfields.hxx>
#include <openggcm/tracing/particle.hxx>
#include <openggcm/util.hxx>

#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

namespace openggcm
{
namespace tracing
{

// e1 = unit(b x xhat), e2 = b x e1, so that (e1, e2, b) is right-handed.
// Not defined for b || xhat.
inline std::pair<double3, double3> gyro_basis(const double3 &b)
{
  constexpr double eps = 1e-8;
  double3 e1 = cross(b, double3{1.0, 0.0, 0.0});
  double n = norm(e1);
  if (n < eps)
  {
    throw std::invalid_argument(
        "gyrophase is not defined for B parallel to the x axis");
  }
  e1 = e1 / n;
  return {e1, cross(b, e1)};
}

class guiding_center
{
public:
  guiding_center(const emfields &emfields, double q, double m,
                 double scale_B = 1.0, double scale_E = 1.0,
                 double scale_r = 1.0)
      : emfields_(emfields), q_over_m_(q / m), scale_B_(scale_B),
        scale_E_(scale_E), scale_r_(scale_r)
  {
  }

  // (x, u) of a particle at time t -> (x_gc, u_par, mu, phi)
  void to_gc(double t, const double3 &x, const double3 &u, double3 &x_gc,
             double &u_par, double &mu, double &phi) const
  {
    double gamma = std::sqrt(1.0 + norm2(u));
    drift d = drift_at(t, x);
    // the gyration is about the E x B drift
    double3 u_gyro_dir = cross(u - gamma * d.beta_E, d.b);
    x_gc = x + (constants::c / (q_over_m_ * d.B_mag * scale_r_)) * u_gyro_dir;

    d = drift_at(t, x_gc);
    u_par = dot(u, d.b);
    double3 u_gyro = u - u_par * d.b - gamma * d.beta_E;
    mu = 0.5 * norm2(u_gyro) * scale_B_ / d.B_mag;
    auto [e1, e2] = gyro_basis(d.b);
    phi = std::atan2(dot(u_gyro, e2), dot(u_gyro, e1));
  }

  // The inverse of to_gc. NaN if the drift exceeds c or the fields are NaN.
  void to_particle(double t, const double3 &x_gc, double u_par, double mu,
                   double phi, double3 &x, double3 &u) const
  {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double rtol = 1e-13; // relative to the gyroradius
    constexpr int max_iter = 100;

    drift d = drift_at(t, x_gc);
    auto [e1, e2] = gyro_basis(d.b);
    double u_g = std::sqrt(2.0 * mu * d.B_mag / scale_B_);
    double3 u_gyro = u_g * (std::cos(phi) * e1 + std::sin(phi) * e2);
    // gamma^2 = 1 + u_par^2 + |u_gyro + gamma beta_E|^2, a quadratic in gamma
    double beta2 = norm2(d.beta_E);
    if (!(beta2 < 1.0))
    {
      x = {nan, nan, nan};
      u = {nan, nan, nan};
      return;
    }
    double cr = dot(u_gyro, d.beta_E);
    double gamma =
        (cr +
         std::sqrt(sqr(cr) + (1.0 - beta2) * (1.0 + sqr(u_par) + sqr(u_g)))) /
        (1.0 - beta2);
    u = u_par * d.b + u_gyro + gamma * d.beta_E;

    // x = x_gc - rho(x), where rho has B(x), E(x) in it: iterate from x_gc
    x = x_gc;
    for (int i = 0; i < max_iter; ++i)
    {
      drift dx = drift_at(t, x);
      double3 rho = (constants::c / (q_over_m_ * dx.B_mag * scale_r_)) *
                    cross(u - gamma * dx.beta_E, dx.b);
      double3 x_new = x_gc - rho;
      if (!std::isfinite(x_new[0]) || !std::isfinite(x_new[1]) ||
          !std::isfinite(x_new[2]))
      {
        x = {nan, nan, nan};
        u = {nan, nan, nan};
        return;
      }
      double change = norm(x_new - x);
      x = x_new;
      if (change <= rtol * norm(rho))
      {
        return;
      }
    }
    throw std::invalid_argument("from_guiding_center: the gyroradius is not "
                                "small compared to the field's scale");
  }

  // Particle rows -> guiding-center rows (the GCA bit gets set, the info is
  // kept)
  particles to_guiding_center(const particles &prts) const
  {
    particles out;
    for (std::size_t n = 0; n < prts.size(); ++n)
    {
      if (is_gca(prts.state(n)))
      {
        throw std::invalid_argument(
            "to_guiding_center: all rows must be particle rows");
      }
      double3 x_gc, u_gc;
      double u_par, mu, phi;
      to_gc(prts.t(n), prts.r(n), prts.u(n), x_gc, u_par, mu, phi);
      u_gc = {u_par, mu, phi};
      out.push_back(prts.id(n), prts.t(n), x_gc, u_gc, with_gca(prts.state(n)));
    }
    return out;
  }

  // Guiding-center rows -> particle rows (the GCA bit gets cleared)
  particles from_guiding_center(const particles &gcs) const
  {
    particles out;
    for (std::size_t n = 0; n < gcs.size(); ++n)
    {
      if (!is_gca(gcs.state(n)))
      {
        throw std::invalid_argument(
            "from_guiding_center: all rows must be guiding-center rows");
      }
      double3 x, u;
      to_particle(gcs.t(n), gcs.r(n), gcs.u(n)[0], gcs.u(n)[1], gcs.u(n)[2], x,
                  u);
      out.push_back(gcs.id(n), gcs.t(n), x, u, without_gca(gcs.state(n)));
    }
    return out;
  }

private:
  struct drift
  {
    double B_mag;
    double3 b;
    double3 beta_E; // E x B / (B^2 c)
  };

  // |B| (T), b and beta_E at position x (in units of scale_r)
  drift drift_at(double t, const double3 &x) const
  {
    double3 B = scale_B_ * emfields_.get().B(t, x);
    double3 E = scale_E_ * emfields_.get().E(t, x);
    double B_mag = norm(B);
    return {B_mag, double3(B / B_mag),
            double3(cross(E, B) / (sqr(B_mag) * constants::c))};
  }

  std::reference_wrapper<const emfields> emfields_;
  double q_over_m_;
  double scale_B_, scale_E_, scale_r_;
};

} // namespace tracing
} // namespace openggcm
