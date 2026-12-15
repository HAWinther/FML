#ifndef FML_MCMC_GAUSSNEWTON_H
#define FML_MCMC_GAUSSNEWTON_H

// =============================================================================
// Best fit by a damped Gauss-Newton (Levenberg-Marquardt) iteration, for posteriors whose likelihood is mostly a sum
// of squares: -2 ln P(x) = |r(x)|^2 + s(x) + const, with r the whitened residuals of the Gaussian likelihoods
// (r = L^-1 (data - model), L the Cholesky factor of their fixed covariance) and of the Gaussian priors, and s the
// -2 ln L of the likelihoods that are not Gaussian in a model vector (e.g. the low-ell Planck likelihoods).
//
//   * Each iteration computes the Jacobian J = dr/dx and the gradient and diagonal curvature of s by finite
//     differences (central by default: 2 d + 1 evaluations, of which only the slow ones solve the theory; forward:
//     d + 1), then solves (A + lambda diag A) dx = -g with A = J^T J + H_s/2, g = J^T r + grad s/2 (A is the Fisher
//     matrix of the Gaussian part, H_s the diagonal curvature of s: the Gauss-Newton approximation of the Hessian of
//     -ln P). A step is accepted if it lowers -2 ln P; otherwise lambda is raised (Marquardt damping, starting from
//     lambda_start = 1e-3 after a rejection at lambda = 0) and the step is tried again.
//   * Fast/slow parameters: the finite differences of the fast parameters (Posterior: fast = cheap because the
//     likelihood caches the theory of the slow ones) are taken at the current point right after it, so they cost
//     only the likelihood. The evaluations of one iteration are independent and spread over the MPI processes (one
//     group per slow point; the current point and the fast differences on process 0).
//   * Convergence: the predicted decrease of -2 ln P for the full step, g^T A^-1 g ("Newton decrement"), is below
//     tol, or an accepted step lowers -2 ln P by less than tol/10. The covariance of the parameters at the best fit is
//     A^-1 (from the Jacobian at the best fit, so it costs nothing extra); it is the Hessian covariance for the
//     Gaussian part and the Laplace approximation of the posterior.
//   * Bounds: finite differences that would leave the prior box become one-sided (no curvature of s along that
//     parameter); a step that would leave it is cut back to the box.
//   * The finite-difference steps are fd_step times the proposal widths (default 0.3): much larger than the
//     numerical noise of the Boltzmann code, small enough for the model to be nearly linear over them.
// =============================================================================

#include <FML/MCMC/Posterior.h>

#include <functional>
#include <string>
#include <vector>

namespace FML::MCMC {

    // The residuals of a point: -2 ln L = |r|^2 + s (+ a constant)
    struct ResidualResult {
        std::vector<double> r;
        double s = 0.0;
        bool ok = false; // false: the theory or a likelihood failed (counts as -2 ln L = +infinity)
    };
    using ResidualFunction = std::function<ResidualResult(const std::vector<double> &)>;

    struct GaussNewtonOptions {
        int max_iterations = 30;
        double tol = 0.01;      // in -2 ln P (as MinimizerOptions::tol)
        double fd_step = 0.3;   // finite-difference steps in units of the proposal widths
        bool central = true;    // central differences (2 d + 1 evaluations), else forward (d + 1)
        double lambda0 = 0.0;   // initial Marquardt damping (0: pure Gauss-Newton)
        double lambda_start = 1e-3;
        int max_tries = 8;      // rejected steps in a row before giving up
        bool verbose = true;
        bool write_system = false; // write g and A at the last Jacobian to <root>.gn.txt (gn_write_system)
    };

    struct GaussNewtonResult {
        std::vector<double> x, derived;
        double logpost = -1e300, loglike = -1e300;
        double minus2lnP = 1e300; // |r|^2 + s + prior terms (up to the constant of the whitening)
        long evals = 0;           // slow evaluations (theory computations), summed over the processes
        long fast_evals = 0;      // evaluations that changed only fast parameters
        int iterations = 0;
        bool converged = false;
        double seconds = 0.0;
        std::vector<std::vector<double>> covariance; // A^-1 at the best fit (empty if not positive definite)
        // the Gauss-Newton system at the last Jacobian (for -ln P: A = J^T J + H_s/2, g = J^T r + grad s/2) and its point
        std::vector<double> system_x, system_g;
        std::vector<std::vector<double>> system_A;
        double chi2() const { return -2.0 * loglike; }
    };

    class GaussNewton {
      public:
        GaussNewton(const Posterior & posterior, ResidualFunction residuals, GaussNewtonOptions options = {});
        GaussNewtonResult run(const std::vector<double> & x0) const;
        // <root>.minimum.txt (as Minimizer::write) and, if the covariance exists, <root>.covmat; <root>.paramnames
        void write(const std::string & root, const GaussNewtonResult & r) const;

      private:
        const Posterior & post;
        ResidualFunction resid;
        GaussNewtonOptions opt;

        struct Eval {
            std::vector<double> r;
            double s = 0.0, f = 1e300; // f = -2 ln P (up to a constant)
            bool ok = false;
        };
        Eval evaluate(const std::vector<double> & x) const;                       // this process
        std::vector<Eval> evaluate_groups(const std::vector<std::vector<std::vector<double>>> & groups,
                                          size_t n_r) const;                       // over the processes
    };

} // namespace FML::MCMC

#endif
