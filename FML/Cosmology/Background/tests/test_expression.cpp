// =====================================================================================================================
// Tests of Expression.h: parsing (precedence, C/SymPy syntax, errors) and the derivatives of automatic differentiation
// against analytic ones and against finite differences of the value. Run with `make run`.
// =====================================================================================================================

#include <FML/tests/TestHelpers.h>
#include <FML/Cosmology/Background/Expression.h>

#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

using namespace FML::COSMOLOGY::BACKGROUND;
using FML::TESTS::check;
using FML::TESTS::check_close;

namespace {
    // every derivative against central differences of the value
    void check_fd(const std::string & text, double phi, double X, const std::vector<double> & p,
                  const std::vector<std::string> & names) {
        const Expression e(text, names);
        auto v = [&](double f, double x) { return e.eval(f, x, p).v; };
        const Jet2 j = e.eval(phi, X, p);
        const double h = 1e-4 * (1.0 + std::abs(phi)), k = 1e-4 * (1.0 + std::abs(X));
        const double dp = (v(phi + h, X) - v(phi - h, X)) / (2 * h);
        const double dx = (v(phi, X + k) - v(phi, X - k)) / (2 * k);
        const double dpp = (v(phi + h, X) - 2 * j.v + v(phi - h, X)) / (h * h);
        const double dxx = (v(phi, X + k) - 2 * j.v + v(phi, X - k)) / (k * k);
        const double dpx = (v(phi + h, X + k) - v(phi + h, X - k) - v(phi - h, X + k) + v(phi - h, X - k)) / (4 * h * k);
        const double s = 1.0 + std::abs(j.v) + std::abs(j.p) + std::abs(j.pp);
        check_close(j.p, dp, 2e-6 * s, text + ": d/dphi");
        check_close(j.x, dx, 2e-6 * s, text + ": d/dX");
        check_close(j.pp, dpp, 2e-4 * s, text + ": d2/dphi2");
        check_close(j.xx, dxx, 2e-4 * s, text + ": d2/dX2");
        check_close(j.px, dpx, 2e-4 * s, text + ": d2/dphidX");
    }
} // namespace

int main() {
    const std::vector<std::string> P = {"p0", "p1", "Lambda"};
    const std::vector<double> pv = {1.7, -0.4, 0.3};
    // values: precedence and syntax
    auto val = [&](const std::string & t, double phi = 0.8, double X = 0.3) { return Expression(t, P).eval(phi, X, pv).v; };
    check_close(val("1 + 2*3"), 7.0, 1e-15, "1 + 2*3");
    check_close(val("2^3^2"), 512.0, 1e-12, "^ is right associative");
    check_close(val("2**3"), 8.0, 1e-15, "** is a power");
    check_close(val("-2^2"), -4.0, 1e-15, "-2^2 = -(2^2)");
    check_close(val("2^-1"), 0.5, 1e-15, "2^-1");
    check_close(val("(1 + 2)*(3 - 4)/2"), -1.5, 1e-15, "parentheses");
    check_close(val("pow(f, 2) + f"), 0.8 * 0.8 + 0.8, 1e-15, "f is phi (C code of the scan)");
    check_close(val("p0*(pow(phi, 2) + phi) - Lambda"), 1.7 * 1.44 - 0.3, 1e-14, "parameters");
    check_close(val("pow(phi, -3)", -0.8), -1.0 / 0.512, 1e-12, "integer power of a negative base");
    check_close(val("X*exp(-p1*phi) + 1.0/2.0*sqrt(X)"), 0.3 * std::exp(0.4 * 0.8) + 0.5 * std::sqrt(0.3), 1e-14,
                "functions");
    check_close(val("M_PI + pi - 2*E + M_E"), 2 * M_PI - M_E, 1e-14, "constants");
    check_close(val("1.5e-3*2"), 3e-3, 1e-18, "exponent notation");
    check(not Expression("p0*phi", P).depends_on_X() and Expression("X + phi", P).depends_on_X(), "depends_on_X");
    // |phi|^k at phi = 0 (a field starting at phi = 0; the theory scan's templates |phi|^k, e^{|phi|^k}
    // with k >= 2): finite value and derivatives, 2 at k = 2 and 0 for k > 2
    for (double k : {2.0, 2.5, 3.0, 4.0, 7.3}) {
        const std::vector<double> q = {k, 0.0, 0.0};
        const Jet2 a = Expression("pow(fabs(phi), p0)", P).eval(0.0, 0.3, q);
        check(std::isfinite(a.v) and std::isfinite(a.p) and std::isfinite(a.pp), "pow(fabs(phi), k) finite at 0");
        check_close(a.v, 0.0, 1e-300, "|0|^k = 0");
        check_close(a.p, 0.0, 1e-300, "d|phi|^k/dphi = 0 at 0");
        check_close(a.pp, k == 2.0 ? 2.0 : 0.0, 1e-12, "d2|phi|^k/dphi2 at 0");
        const Jet2 b = Expression("exp(pow(fabs(phi), p0))", P).eval(0.0, 0.3, q);
        check(std::isfinite(b.v) and std::isfinite(b.p) and std::isfinite(b.pp), "exp(|phi|^k) finite at 0");
        check_close(b.v, 1.0, 1e-15, "exp(|0|^k) = 1");
        check_close(b.pp, k == 2.0 ? 2.0 : 0.0, 1e-12, "d2 exp(|phi|^k) at 0");
        for (double phi : {-0.37, 0.21})
            check_fd("pow(fabs(phi), p0)", phi, 0.3, q, P), check_fd("exp(pow(fabs(phi), p0))", phi, 0.3, q, P);
    }
    // errors
    for (const char * bad : {"phi +", "foo(phi)", "q*phi", "(phi", "phi)", "pow(phi)", "2 phi", ""}) {
        bool threw = false;
        try {
            Expression(bad, P);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        check(threw, std::string("rejects [") + bad + "]");
    }
    // analytic derivatives
    {
        const Jet2 j = Expression("X*X*phi + exp(2*phi)*X - Lambda", P).eval(0.8, 0.3, pv);
        check_close(j.p, 0.09 + 2 * std::exp(1.6) * 0.3, 1e-13, "d/dphi analytic");
        check_close(j.x, 2 * 0.3 * 0.8 + std::exp(1.6), 1e-13, "d/dX analytic");
        check_close(j.pp, 4 * std::exp(1.6) * 0.3, 1e-13, "d2/dphi2 analytic");
        check_close(j.px, 2 * 0.3 + 2 * std::exp(1.6), 1e-13, "d2/dphidX analytic");
        check_close(j.xx, 2 * 0.8, 1e-13, "d2/dX2 analytic");
    }
    // against finite differences: the kinds of terms of the scan's grammar and the families' Lagrangians
    for (const char * t : {"p0*(pow(f, 2) + f)", "exp(p1*phi)", "pow(phi, 2)*exp(-phi) + p0/(1 + phi*phi)",
                           "1 + phi/p0 + pow(phi, 2)/2", "X - p0*exp(-p1*phi)", "X + p0*pow(X, 2)*phi",
                           "p0*X*exp(phi)*log(1 + X)", "sqrt(1 + 2*X)*cosh(phi) - Lambda", "pow(X, 1.5)*tanh(phi)",
                           "sin(phi*X) + cos(X)/(2 + phi)", "pow(1 + X, p0)*atan(phi)", "asinh(phi*X) + abs(phi - 3)",
                           "X^2/(1+phi^2)^0.5", "p0*pow(phi, -2)*X"})
        check_fd(t, 0.8, 0.3, pv, P);
    return FML::TESTS::summary("Expression");
}
