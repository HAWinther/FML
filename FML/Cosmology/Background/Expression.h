#ifndef FML_COSMOLOGY_BACKGROUND_EXPRESSION_H
#define FML_COSMOLOGY_BACKGROUND_EXPRESSION_H

// =====================================================================================================================
// Functions of the scalar field phi and its kinetic term X given as text (the Lagrangians of horndeski_lagrangian, the
// potential and coupling of coupled_quintessence_general), evaluated with their first and second derivatives by
// forward-mode automatic differentiation (Jet2: value, d/dphi, d/dX, d2/dphi2, d2/dphidX, d2/dX2; exact, no finite
// differences).
//
// Syntax (C, Python and SymPy's ccode/str output): numbers (1, 2.5, 1e-3), the variables phi (also f) and X, named
// parameters (Expression::parameter_names(): p0 ... p9 and the models' own), + - * /, ^ and ** (power, right
// associative), unary + -, parentheses, and the functions exp log sqrt sin cos tan sinh cosh tanh asinh atan abs
// pow(a, b) and the constants pi, M_PI, E, M_E. A power with a constant integer exponent (x^2, pow(x, -3)) is a product,
// valid for negative x; other powers are exp(b log a) (need a > 0).
//
//   Expression e("p0*(pow(phi, 2) + phi) - Lambda", {"p0", "Lambda"});
//   Jet2 j = e.eval(phi, X, {1.5, 0.7});   // j.v, j.p (d/dphi), j.x (d/dX), j.pp, j.px, j.xx
// =====================================================================================================================

#include <cctype>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace FML::COSMOLOGY::BACKGROUND {

    /// A value with its derivatives up to second order in (phi, X)
    struct Jet2 {
        double v = 0.0, p = 0.0, x = 0.0, pp = 0.0, px = 0.0, xx = 0.0;
        static Jet2 constant(double c) { return Jet2{c, 0, 0, 0, 0, 0}; }
    };

    inline Jet2 operator+(const Jet2 & a, const Jet2 & b) {
        return {a.v + b.v, a.p + b.p, a.x + b.x, a.pp + b.pp, a.px + b.px, a.xx + b.xx};
    }
    inline Jet2 operator-(const Jet2 & a, const Jet2 & b) {
        return {a.v - b.v, a.p - b.p, a.x - b.x, a.pp - b.pp, a.px - b.px, a.xx - b.xx};
    }
    inline Jet2 operator-(const Jet2 & a) { return {-a.v, -a.p, -a.x, -a.pp, -a.px, -a.xx}; }
    inline Jet2 operator*(const Jet2 & a, const Jet2 & b) {
        return {a.v * b.v,
                a.p * b.v + a.v * b.p,
                a.x * b.v + a.v * b.x,
                a.pp * b.v + 2.0 * a.p * b.p + a.v * b.pp,
                a.px * b.v + a.p * b.x + a.x * b.p + a.v * b.px,
                a.xx * b.v + 2.0 * a.x * b.x + a.v * b.xx};
    }
    /// f(u) from f(u.v), f'(u.v), f''(u.v) (chain rule)
    inline Jet2 chain(const Jet2 & u, double f, double f1, double f2) {
        return {f,
                f1 * u.p,
                f1 * u.x,
                f2 * u.p * u.p + f1 * u.pp,
                f2 * u.p * u.x + f1 * u.px,
                f2 * u.x * u.x + f1 * u.xx};
    }
    inline Jet2 operator/(const Jet2 & a, const Jet2 & b) {
        const double r = 1.0 / b.v;
        return a * chain(b, r, -r * r, 2.0 * r * r * r);
    }
    inline Jet2 exp(const Jet2 & u) {
        const double e = std::exp(u.v);
        return chain(u, e, e, e);
    }
    inline Jet2 log(const Jet2 & u) { return chain(u, std::log(u.v), 1.0 / u.v, -1.0 / (u.v * u.v)); }
    /// u^n for an integer n (any sign of u)
    inline Jet2 ipow(const Jet2 & u, int n) {
        if (n == 0)
            return Jet2::constant(1.0);
        const double f = std::pow(u.v, n), f1 = n * std::pow(u.v, n - 1), f2 = n * (n - 1) * std::pow(u.v, n - 2);
        return chain(u, f, f1, n == 1 ? 0.0 : f2);
    }
    inline Jet2 pow(const Jet2 & a, const Jet2 & b) {
        const bool const_exponent = b.p == 0.0 && b.x == 0.0 && b.pp == 0.0 && b.px == 0.0 && b.xx == 0.0;
        if (const_exponent) {
            const double n = b.v;
            if (n == std::round(n) and std::abs(n) < 1e6)
                return ipow(a, int(n));
            return chain(a, std::pow(a.v, n), n * std::pow(a.v, n - 1.0), n * (n - 1.0) * std::pow(a.v, n - 2.0));
        }
        return exp(b * log(a));
    }

    class Expression {
      public:
        Expression() = default;
        /// text: the expression; parameter_names: the names it may use besides phi, f and X
        Expression(const std::string & text, const std::vector<std::string> & parameter_names)
            : src(text), names(parameter_names) {
            pos = 0;
            if (trim(text).empty())
                throw std::invalid_argument("Expression: empty");
            root = parse_sum();
            skip();
            if (pos != src.size())
                throw std::invalid_argument("Expression [" + src + "]: unexpected '" + src.substr(pos) + "'");
            uses_X = mentions(root.get(), Node::X);
        }
        const std::string & text() const { return src; }
        bool empty() const { return root == nullptr; }
        /// true if the expression depends on X (else only phi and the parameters)
        bool depends_on_X() const { return uses_X; }
        /// The value and its derivatives at (phi, X); params in the order of the parameter names
        Jet2 eval(double phi, double X, const std::vector<double> & params) const {
            if (not root)
                throw std::logic_error("Expression: evaluated before it was set");
            if (params.size() < names.size())
                throw std::invalid_argument("Expression [" + src + "]: needs " + std::to_string(names.size()) +
                                            " parameter values");
            return eval(root.get(), phi, X, params);
        }

      private:
        struct Node {
            enum Kind { Const, Phi, X, Param, Add, Sub, Mul, Div, Pow, Neg, Func } kind;
            double c = 0.0;
            int index = 0;      // parameter index
            std::string fname;  // function
            std::shared_ptr<Node> a, b;
        };
        std::string src;
        std::vector<std::string> names;
        std::shared_ptr<Node> root;
        bool uses_X = false;
        size_t pos = 0;

        static std::string trim(const std::string & s) {
            const auto i = s.find_first_not_of(" \t\r\n"), j = s.find_last_not_of(" \t\r\n");
            return i == std::string::npos ? "" : s.substr(i, j - i + 1);
        }
        static bool mentions(const Node * n, Node::Kind k) {
            return n and (n->kind == k or mentions(n->a.get(), k) or mentions(n->b.get(), k));
        }
        std::invalid_argument error(const std::string & what) const {
            return std::invalid_argument("Expression [" + src + "] at position " + std::to_string(pos) + ": " + what);
        }
        void skip() {
            while (pos < src.size() and std::isspace(static_cast<unsigned char>(src[pos])))
                pos++;
        }
        bool accept(const std::string & t) {
            skip();
            if (src.compare(pos, t.size(), t) == 0) {
                pos += t.size();
                return true;
            }
            return false;
        }
        static std::shared_ptr<Node> make(Node::Kind k, std::shared_ptr<Node> a = {}, std::shared_ptr<Node> b = {}) {
            auto n = std::make_shared<Node>();
            n->kind = k;
            n->a = std::move(a);
            n->b = std::move(b);
            return n;
        }
        std::shared_ptr<Node> parse_sum() {
            auto n = parse_product();
            for (;;) {
                if (accept("+"))
                    n = make(Node::Add, std::move(n), parse_product());
                else if (accept("-"))
                    n = make(Node::Sub, std::move(n), parse_product());
                else
                    return n;
            }
        }
        std::shared_ptr<Node> parse_product() {
            auto n = parse_unary();
            for (;;) {
                skip();
                if (accept("*"))
                    n = make(Node::Mul, std::move(n), parse_unary());
                else if (accept("/"))
                    n = make(Node::Div, std::move(n), parse_unary());
                else
                    return n;
            }
        }
        std::shared_ptr<Node> parse_unary() {
            if (accept("-"))
                return make(Node::Neg, parse_unary());
            if (accept("+"))
                return parse_unary();
            return parse_power();
        }
        std::shared_ptr<Node> parse_power() {
            auto base = parse_atom();
            skip();
            if (accept("**") or accept("^"))
                return make(Node::Pow, std::move(base), parse_unary()); // right associative, -x^-2 = -(x^(-2))
            return base;
        }
        std::shared_ptr<Node> parse_atom() {
            skip();
            if (pos >= src.size())
                throw error("unexpected end");
            const char ch = src[pos];
            if (ch == '(') {
                pos++;
                auto n = parse_sum();
                if (not accept(")"))
                    throw error("missing ')'");
                return n;
            }
            if (std::isdigit(static_cast<unsigned char>(ch)) or ch == '.') {
                size_t used = 0;
                double v;
                try {
                    v = std::stod(src.substr(pos), &used);
                } catch (const std::exception &) {
                    throw error("bad number");
                }
                pos += used;
                auto n = make(Node::Const);
                n->c = v;
                return n;
            }
            if (std::isalpha(static_cast<unsigned char>(ch)) or ch == '_') {
                const size_t start = pos;
                while (pos < src.size() and (std::isalnum(static_cast<unsigned char>(src[pos])) or src[pos] == '_'))
                    pos++;
                const std::string id = src.substr(start, pos - start);
                skip();
                if (pos < src.size() and src[pos] == '(') { // a function
                    pos++;
                    auto n = make(Node::Func, parse_sum());
                    n->fname = id;
                    if (id == "pow") {
                        if (not accept(","))
                            throw error("pow needs two arguments");
                        n->b = parse_sum();
                        n->kind = Node::Pow;
                    } else {
                        static const char * known[] = {"exp", "log", "sqrt", "sin", "cos", "tan", "sinh",
                                                       "cosh", "tanh", "asinh", "atan", "abs", "fabs"};
                        bool ok = false;
                        for (const char * k : known)
                            ok = ok or id == k;
                        if (not ok)
                            throw error("unknown function '" + id + "'");
                    }
                    if (not accept(")"))
                        throw error("missing ')' after the arguments of " + id);
                    return n;
                }
                if (id == "phi" or id == "f")
                    return make(Node::Phi);
                if (id == "X")
                    return make(Node::X);
                if (id == "pi" or id == "M_PI") {
                    auto n = make(Node::Const);
                    n->c = M_PI;
                    return n;
                }
                if (id == "E" or id == "M_E") {
                    auto n = make(Node::Const);
                    n->c = M_E;
                    return n;
                }
                for (size_t i = 0; i < names.size(); i++)
                    if (names[i] == id) {
                        auto n = make(Node::Param);
                        n->index = int(i);
                        return n;
                    }
                std::string list;
                for (const auto & s : names)
                    list += " " + s;
                throw error("unknown name '" + id + "' (variables phi, X; parameters" + list + ")");
            }
            throw error(std::string("unexpected '") + ch + "'");
        }

        static Jet2 eval(const Node * n, double phi, double X, const std::vector<double> & params) {
            switch (n->kind) {
                case Node::Const:
                    return Jet2::constant(n->c);
                case Node::Phi:
                    return Jet2{phi, 1.0, 0.0, 0.0, 0.0, 0.0};
                case Node::X:
                    return Jet2{X, 0.0, 1.0, 0.0, 0.0, 0.0};
                case Node::Param:
                    return Jet2::constant(params[size_t(n->index)]);
                case Node::Add:
                    return eval(n->a.get(), phi, X, params) + eval(n->b.get(), phi, X, params);
                case Node::Sub:
                    return eval(n->a.get(), phi, X, params) - eval(n->b.get(), phi, X, params);
                case Node::Mul:
                    return eval(n->a.get(), phi, X, params) * eval(n->b.get(), phi, X, params);
                case Node::Div:
                    return eval(n->a.get(), phi, X, params) / eval(n->b.get(), phi, X, params);
                case Node::Pow:
                    return pow(eval(n->a.get(), phi, X, params), eval(n->b.get(), phi, X, params));
                case Node::Neg:
                    return -eval(n->a.get(), phi, X, params);
                case Node::Func: {
                    const Jet2 u = eval(n->a.get(), phi, X, params);
                    const double v = u.v;
                    const std::string & f = n->fname;
                    if (f == "exp")
                        return exp(u);
                    if (f == "log")
                        return log(u);
                    if (f == "sqrt") {
                        const double s = std::sqrt(v);
                        return chain(u, s, 0.5 / s, -0.25 / (s * v));
                    }
                    if (f == "sin")
                        return chain(u, std::sin(v), std::cos(v), -std::sin(v));
                    if (f == "cos")
                        return chain(u, std::cos(v), -std::sin(v), -std::cos(v));
                    if (f == "tan") {
                        const double t = std::tan(v), s = 1.0 + t * t;
                        return chain(u, t, s, 2.0 * t * s);
                    }
                    if (f == "sinh")
                        return chain(u, std::sinh(v), std::cosh(v), std::sinh(v));
                    if (f == "cosh")
                        return chain(u, std::cosh(v), std::sinh(v), std::cosh(v));
                    if (f == "tanh") {
                        const double t = std::tanh(v), s = 1.0 - t * t;
                        return chain(u, t, s, -2.0 * t * s);
                    }
                    if (f == "asinh") {
                        const double r = 1.0 / std::sqrt(1.0 + v * v);
                        return chain(u, std::asinh(v), r, -v * r * r * r);
                    }
                    if (f == "atan") {
                        const double r = 1.0 / (1.0 + v * v);
                        return chain(u, std::atan(v), r, -2.0 * v * r * r);
                    }
                    if (f == "abs" or f == "fabs") {
                        const double s = v < 0.0 ? -1.0 : 1.0;
                        return chain(u, std::abs(v), s, 0.0);
                    }
                    throw std::logic_error("Expression: unknown function " + f);
                }
            }
            throw std::logic_error("Expression: bad node");
        }
    };

    /// The names of the shape parameters of the expression models (p0 ... p9) and the values of their model parameters
    /// (<prefix>p0 ... <prefix>p9)
    inline std::vector<std::string> expression_parameter_names() {
        std::vector<std::string> n;
        for (int i = 0; i < 10; i++)
            n.push_back("p" + std::to_string(i));
        return n;
    }
    inline std::vector<double> expression_parameter_values(const std::map<std::string, double> & m,
                                                           const std::string & prefix) {
        std::vector<double> v;
        for (const auto & n : expression_parameter_names())
            v.push_back(m.at(prefix + n));
        return v;
    }

} // namespace FML::COSMOLOGY::BACKGROUND

#endif
