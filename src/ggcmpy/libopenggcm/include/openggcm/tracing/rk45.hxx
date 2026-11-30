#pragma once

// Adaptive Runge-Kutta 5(4) (Dormand and Prince), written to follow scipy's
// scipy.integrate.RK45: the same coefficients, initial step selection, error
// norm and step size control. Given the same problem, it takes the same steps
// (up to roundoff), which is how it is tested.
//
//   rk45<N> solver(f, t0, y0, t_bound, rtol, atol);
//   while (solver.status() == rk45<N>::status_type::running)
//   {
//     solver.step();
//     // solver.t(), solver.y(), and solver.interpolate(t) for t in
//     // [solver.t_old(), solver.t()]
//   }
//
// Components with atol = infinity do not take part in the error control.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>

namespace openggcm
{
namespace tracing
{

template <std::size_t N> class rk45
{
public:
  using vec = std::array<double, N>;
  using rhs_type = std::function<vec(double, const vec &)>;
  enum class status_type
  {
    running,
    finished,
    failed
  };

  rk45(rhs_type f, double t0, const vec &y0, double t_bound, double rtol,
       const vec &atol,
       double max_step = std::numeric_limits<double>::infinity(),
       std::optional<double> first_step = std::nullopt)
      : f_(std::move(f)), t_(t0), y_(y0), t_bound_(t_bound),
        rtol_(std::max(rtol, 100.0 * eps)), atol_(atol), max_step_(max_step),
        direction_(t_bound >= t0 ? 1.0 : -1.0)
  {
    fy_ = f_(t_, y_);
    h_abs_ = first_step ? *first_step : select_initial_step();
  }

  status_type status() const { return status_; }
  double t() const { return t_; }
  double t_old() const { return t_old_; }
  const vec &y() const { return y_; }
  const vec &y_old() const { return y_old_; }
  // the size of the last step taken, with its sign
  double h_previous() const { return h_previous_; }
  // the right-hand side at (t, y)
  const vec &f() const { return fy_; }

  // One step of the solver. Returns false (and the status is failed) if the
  // step size became too small.
  bool step()
  {
    if (status_ != status_type::running)
    {
      return false;
    }
    if (n_steps_ == 0 && t_ == t_bound_)
    {
      // a zero-length interval
      t_old_ = t_;
      y_old_ = y_;
      status_ = status_type::finished;
      return true;
    }
    if (!step_impl())
    {
      status_ = status_type::failed;
      return false;
    }
    n_steps_++;
    if (direction_ * (t_ - t_bound_) >= 0.0)
    {
      status_ = status_type::finished;
    }
    return true;
  }

  // The dense output of the last step, for t in [t_old, t]: a quartic
  // polynomial in (t - t_old) / h.
  vec interpolate(double t) const
  {
    double x = (t - t_old_) / h_previous_;
    double p[4];
    p[0] = x;
    for (int j = 1; j < 4; ++j)
    {
      p[j] = p[j - 1] * x;
    }
    vec y;
    for (std::size_t i = 0; i < N; ++i)
    {
      double q = 0.0;
      for (int j = 0; j < 4; ++j)
      {
        double Q = 0.0;
        for (int s = 0; s < 7; ++s)
        {
          Q += K_[s][i] * P[s][j];
        }
        q += Q * p[j];
      }
      y[i] = y_old_[i] + h_previous_ * q;
    }
    return y;
  }

private:
  static constexpr double eps = std::numeric_limits<double>::epsilon();
  static constexpr double safety = 0.9;
  static constexpr double min_factor = 0.2;
  static constexpr double max_factor = 10.0;
  static constexpr double error_exponent = -1.0 / 5.0; // order 4, plus one

  // the RMS norm, as scipy's norm
  static double rms(const vec &x)
  {
    double s = 0.0;
    for (double v : x)
    {
      s += v * v;
    }
    return std::sqrt(s) / std::sqrt(static_cast<double>(N));
  }

  double select_initial_step() const
  {
    double interval = std::abs(t_bound_ - t_);
    if (interval == 0.0)
    {
      return 0.0;
    }
    vec scale, y0s, f0s;
    for (std::size_t i = 0; i < N; ++i)
    {
      scale[i] = atol_[i] + std::abs(y_[i]) * rtol_;
      y0s[i] = y_[i] / scale[i];
      f0s[i] = fy_[i] / scale[i];
    }
    double d0 = rms(y0s), d1 = rms(f0s);
    double h0 = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
    h0 = std::min(h0, interval);
    vec y1;
    for (std::size_t i = 0; i < N; ++i)
    {
      y1[i] = y_[i] + h0 * direction_ * fy_[i];
    }
    vec f1 = f_(t_ + h0 * direction_, y1);
    vec df;
    for (std::size_t i = 0; i < N; ++i)
    {
      df[i] = (f1[i] - fy_[i]) / scale[i];
    }
    double d2 = rms(df) / h0;
    double h1 = (d1 <= 1e-15 && d2 <= 1e-15)
                    ? std::max(1e-6, h0 * 1e-3)
                    : std::pow(0.01 / std::max(d1, d2), 1.0 / 5.0);
    return std::min({100.0 * h0, h1, interval, max_step_});
  }

  bool step_impl()
  {
    double min_step =
        10.0 *
        std::abs(std::nextafter(
                     t_, direction_ * std::numeric_limits<double>::infinity()) -
                 t_);
    double h_abs = h_abs_;
    if (h_abs > max_step_)
    {
      h_abs = max_step_;
    }
    else if (h_abs < min_step)
    {
      h_abs = min_step;
    }

    bool rejected = false;
    while (true)
    {
      if (h_abs < min_step)
      {
        return false;
      }
      double h = h_abs * direction_;
      double t_new = t_ + h;
      if (direction_ * (t_new - t_bound_) > 0.0)
      {
        t_new = t_bound_;
      }
      h = t_new - t_;
      h_abs = std::abs(h);

      // the stages
      K_[0] = fy_;
      for (int s = 1; s < 6; ++s)
      {
        vec ys;
        for (std::size_t i = 0; i < N; ++i)
        {
          double dy = 0.0;
          for (int j = 0; j < s; ++j)
          {
            dy += K_[j][i] * A[s][j];
          }
          ys[i] = y_[i] + dy * h;
        }
        K_[s] = f_(t_ + C[s] * h, ys);
      }
      vec y_new;
      for (std::size_t i = 0; i < N; ++i)
      {
        double dy = 0.0;
        for (int j = 0; j < 6; ++j)
        {
          dy += K_[j][i] * B[j];
        }
        y_new[i] = y_[i] + h * dy;
      }
      vec f_new = f_(t_ + h, y_new);
      K_[6] = f_new;

      // error norm
      vec err;
      for (std::size_t i = 0; i < N; ++i)
      {
        double e = 0.0;
        for (int s = 0; s < 7; ++s)
        {
          e += K_[s][i] * E[s];
        }
        double scale =
            atol_[i] + std::max(std::abs(y_[i]), std::abs(y_new[i])) * rtol_;
        err[i] = e * h / scale;
      }
      double error_norm = rms(err);

      if (error_norm < 1.0)
      {
        double factor =
            error_norm == 0.0
                ? max_factor
                : std::min(max_factor,
                           safety * std::pow(error_norm, error_exponent));
        if (rejected)
        {
          factor = std::min(1.0, factor);
        }
        h_abs *= factor;

        h_previous_ = h;
        t_old_ = t_;
        y_old_ = y_;
        t_ = t_new;
        y_ = y_new;
        h_abs_ = h_abs;
        fy_ = f_new;
        return true;
      }
      h_abs *=
          std::max(min_factor, safety * std::pow(error_norm, error_exponent));
      rejected = true;
    }
  }

  static constexpr double A[6][5] = {
      {0.0, 0.0, 0.0, 0.0, 0.0},
      {0.2, 0.0, 0.0, 0.0, 0.0},
      {0.075, 0.225, 0.0, 0.0, 0.0},
      {0.9777777777777777, -3.7333333333333334, 3.5555555555555554, 0.0, 0.0},
      {2.9525986892242035, -11.595793324188385, 9.822892851699436,
       -0.2908093278463649, 0.0},
      {2.8462752525252526, -10.757575757575758, 8.906422717743473,
       0.2784090909090909, -0.2735313036020583}};
  static constexpr double B[6] = {0.09114583333333333, 0.0,
                                  0.44923629829290207, 0.6510416666666666,
                                  -0.322376179245283,  0.13095238095238096};
  static constexpr double C[6] = {0.0, 0.2, 0.3, 0.8, 0.8888888888888888, 1.0};
  static constexpr double E[7] = {-0.0012326388888888888,
                                  0.0,
                                  0.0042527702905061394,
                                  -0.03697916666666667,
                                  0.05086379716981132,
                                  -0.0419047619047619,
                                  0.025};
  static constexpr double P[7][4] = {
      {1.0, -2.8535800653862835, 3.0717434641059005, -1.1270175653862835},
      {0.0, 0.0, 0.0, 0.0},
      {0.0, 4.023133379230305, -6.249321565289, 2.675424484351598},
      {0.0, -3.7324019615885042, 10.068970589843675, -5.685526961588504},
      {0.0, 2.5548038301849423, -6.399112377351017, 3.5219323679207912},
      {0.0, -1.3744241142186024, 3.272657752246729, -1.7672812570757455},
      {0.0, 1.3824689317781436, -3.764937863556287, 2.382468931778144}};

  rhs_type f_;
  double t_, t_old_ = 0.0;
  vec y_, y_old_{}, fy_{};
  double t_bound_, rtol_;
  vec atol_;
  double max_step_;
  double direction_;
  double h_abs_ = 0.0, h_previous_ = 0.0;
  std::array<vec, 7> K_{};
  std::size_t n_steps_ = 0;
  status_type status_ = status_type::running;
};

} // namespace tracing
} // namespace openggcm
