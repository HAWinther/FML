#ifndef ODESOLVER_HEADER
#define ODESOLVER_HEADER
#include <gsl/gsl_errno.h>
#include <gsl/gsl_integration.h>
#include <gsl/gsl_odeiv2.h>

#include <functional>
#include <iomanip>
#include <iostream>
#include <vector>

#ifdef USE_MPI
#include <mpi.h>
#endif

namespace FML {

    /// This nanespace contains various solvers
    namespace SOLVERS {

        /// This namespace contains solvers for (coupled) ordinary differential equations.
        namespace ODESOLVER {

            // The fiducial stepper if not provided by the user
#ifndef ODESOLVER_FIDUCIAL_STEPPER
#define ODESOLVER_FIDUCIAL_STEPPER gsl_odeiv2_step_rk2
#endif

            using DVector = std::vector<double>;
            using DVector2D = std::vector<DVector>;
            using ODEFunctionPointer = int (*)(double, const double[], double[], void *);
            using ODEFunctionPointerJacobian = int (*)(double, const double[], double[], double[], void *);
            using ODEFunction = std::function<int(double, const double *, double *)>;
            using ODEFunctionJacobian = std::function<int(double, const double *, double *, double *)>;

            extern ODEFunctionJacobian * no_jacobian_ptr;

            //===================================================
            ///
            /// This is a wrapper around the GSL library to easily
            /// solve ODEs and return the data in whatever format
            /// you want. Safe to use within OpenMP threads as
            /// long as spline is not created within a thread!
            ///
            /// Supplying an x-array the solution will be stored at
            /// each of the points in the array (must be monotonic)
            ///
            /// Example use:
            /// Solve the system dy0/dx=y1, dy1/dx=-y0 with
            /// y0 = 2.0 and y1 = -2.0 on the interval [0,1]
            /// and store the solution at x = 0.0, 0.25, 0.5 and 1.0
            ///
            ///---------------------------------------------------
            /// ODEFunction dydx = [&](double x, const double *y, double *dydx){
            ///   dydx[0] =  y[1];
            ///   dydx[1] = -y[0];
            ///   return GSL_SUCCESS;
            /// };
            /// DVector yini{2.0, -2.0}
            /// DVector x_array{0.0, 0.25, 0.5, 1.0};
            /// ODESolver ode;
            /// ode.solve(dydx, x_array, yini);
            /// auto solution = ode.get_data();
            ///---------------------------------------------------
            ///
            /// If the solver throws (or the GSL driver fails) the old data is not valid.
            ///
            /// Choices of steppers (fiducial one set below). NB: the fiducial rk2 is robust, but higher order steppers
            /// like rkf45 or rk8pd are often much more efficient: for y'' = -y on [0,1000] with the fiducial accuracy
            /// rk2 needs ~350000 function calls (error 2e-5) and rk8pd ~15000 (error 2e-7).
            /// The implicit steppers rk1imp, rk2imp, rk4imp, bsimp and msbdf require the jacobian
            /// (an error is thrown if it is not provided, unless set_finite_difference_jacobian(true) was called:
            /// then it is computed by forward finite differences of the ODE function):
            /// gsl_odeiv2_step_rk2;
            /// gsl_odeiv2_step_rk4;
            /// gsl_odeiv2_step_rkf45;
            /// gsl_odeiv2_step_rkck;
            /// gsl_odeiv2_step_rk8pd;
            /// gsl_odeiv2_step_rk2imp;
            /// gsl_odeiv2_step_rk4imp;
            /// gsl_odeiv2_step_bsimp;
            /// gsl_odeiv2_step_rk1imp;
            /// gsl_odeiv2_step_msadams;
            /// gsl_odeiv2_step_msbdf;
            ///
            /// Compile time defines:
            ///
            /// USE_MPI                    : Use MPI (only change is in how errors are handled)
            ///
            /// ODESOLVER_THROW_ON_ERROR   : Throw std::runtime_error also with USE_MPI (instead of MPI_Abort),
            ///                              so that the caller can catch it (e.g. an MCMC rejecting a point)
            ///
            /// ODESOLVER_FIDUCIAL_STEPPER : The choice of stepper
            ///
            //===================================================

            class ODESolver {
              private:
                // Fiducial accuracy parameters
                double hstart = 1e-3;
                unsigned long max_steps = 0; // per output interval (0: no limit; GSL's driver nmax)
                double abserr = 1e-7;
                double relerr = 1e-7;

                bool verbose = false;
                bool finite_difference_jacobian = false;

                int nequations = 1;
                int num_x_points = 0;

                std::vector<DVector> data{};
                std::vector<DVector> derivative_data{};

                void throw_error(std::string errormessage) const;

              public:
                ODESolver() = default;
                ODESolver(double hstart, double abserr, double relerr);
                ODESolver(const ODESolver & rhs) = delete;
                ODESolver & operator=(const ODESolver & rhs) = delete;

                void solve(ODEFunctionPointer ode_equation,
                           void * parameters,
                           const DVector & xarr,
                           const DVector & yinitial,
                           const gsl_odeiv2_step_type * stepper = ODESOLVER_FIDUCIAL_STEPPER,
                           ODEFunctionPointerJacobian jacobian = nullptr);

                /// Solve the ODE defined by the ode_equation. We solve it from the first to the last point in the xarr
                /// and store the value of the solution in all points in xarr. The initial value is in yinitial and
                /// we have the option to choose a stepper and provide the jacobian if the stepper requires that
                void solve(const ODEFunction & ode_equation,
                           const DVector & xarr,
                           const DVector & yinitial,
                           const gsl_odeiv2_step_type * stepper = ODESOLVER_FIDUCIAL_STEPPER,
                           const ODEFunctionJacobian & jacobian = *no_jacobian_ptr);

                /// Implicit steppers without a jacobian: compute it by forward finite differences of the ODE
                /// function (relative step 1e-8; n + 2 calls per jacobian) instead of throwing
                void set_finite_difference_jacobian(bool onoff);

                /// Show info while solving or not
                void set_verbose(bool onoff);
                /// Set the accuracy parameters (first guess for the step-size, the absolute and relative error)
                void set_accuracy(const double hstart, const double abserr, const double relerr);
                /// At most n steps between two output points (0: no limit, the default); more is an error (thrown as
                /// any failure of the driver), so that a solution running into a singular point fails instead of
                /// taking ever smaller steps
                void set_max_steps(unsigned long n) { max_steps = n; }

                /// Get the solution at the end point
                DVector get_final_data() const;
                /// Get the solution for a given component at the end point
                double get_final_data_by_component(int icomponent) const;

                /// Get all the data z_ij = ( y_j(xarr_i) ), i.e. data[ix][icomponent]
                DVector2D get_data() const;

                /// Get all the data transposed z_ij = ( y_i(xarr_j) ), i.e. data[icomponent][ix]
                DVector2D get_data_transpose() const;

                /// Get the data for a particular component y_i(xarr)
                DVector get_data_by_component(int icomponent) const;

                /// Get the data at a particular x-index y(xarr_i)
                DVector get_data_by_xindex(int ix) const;

                /// Get all the data for the derivatives z_ij = ( dy_j/dx(xarr_i) ), i.e. data[ix][icomponent]. The
                /// derivatives are computed by calling the ODE function at the solution (not finite differences)
                DVector2D get_derivative_data() const;

                /// Get the data dy_i/dx(xarr) for the derivatives for a particular component
                DVector get_derivative_data_by_component(int icomponent) const;
            };
        } // namespace ODESOLVER
    } // namespace SOLVERS
} // namespace FML
#endif
