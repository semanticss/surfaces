#include <iostream>
#include <iomanip>
#include <cmath>
#include <map>
#include <string>
#include <fstream>
#include <Eigen/Dense>
#include <vector>
#include <functional>

using namespace std;

// type aliases for convenience.
using Vec3 = Eigen::Vector3d;
using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;
using State = Eigen::Vector4d;

class Surface {
    public:
        using Parameterization = std::function<Vec3(double, double)>;

        explicit Surface(Parameterization x) : x_(std::move(x)) {}

        Vec3 get_value(double u, double v) const { return x_(u,v); }

        Vec3 dx_du(double u, double v) const {
            return (x_(u + h_, v) - x_(u - h_, v)) / (2 * h_);
        }

        Vec3 dx_dv(double u, double v) const {
            return (x_(u, v + h_) - x_(u, v - h_)) / (2 * h_);
        }

        Mat2 metric(double u, double v) const {
            Vec3 a = dx_du(u,v), b = dx_dv(u, v);
            Mat2 g;
            g << a.dot(a), a.dot(b),
                 a.dot(b), b.dot(b);
            return g;
        }
        
        Vec2 find_geodesic_accel(const State& initialConditions) const {
            Vec2 geodesicEquations;
            double u = initialConditions(0);
            double v = initialConditions(1);
            double udot = initialConditions(2);
            double vdot = initialConditions(3);

            Mat2 riemannian_metric = metric(u, v);
            Mat2 riemannian_metric_u = (metric(u + h_, v) - metric(u - h_, v)) / (2 * h_);
            Mat2 riemannian_metric_v = (metric(u, v + h_) - metric(u, v - h_)) / (2 * h_);
            double eu = riemannian_metric_u(0,0);
            double fu = riemannian_metric_u(0,1);
            double gu = riemannian_metric_u(1,1);
            double ev = riemannian_metric_v(0,0);
            double fv = riemannian_metric_v(0,1);
            double gv = riemannian_metric_v(1,1);
            geodesicEquations << (0.5 * ((eu * pow(udot, 2)) + (2 * fu * udot * vdot) + (gu * pow(vdot, 2)))) - ((eu * udot + ev * vdot) * udot) - ((fu * udot + fv * vdot) * vdot),
                                 (0.5 * ((ev * pow(udot, 2)) + (2 * fv * udot * vdot) + (gv * pow(vdot, 2)))) - ((fu * udot + fv * vdot) * udot) - ((gu * udot + gv * vdot) * vdot);
            
            return riemannian_metric.ldlt().solve(geodesicEquations);
        }

        std::vector<State> RK4(const State& s0, double stepsize, double time) const {
            int n = (int)(time / stepsize);
            std::vector<State> trajectory;
            State k1, k2, k3, k4;

            State final = s0;
            trajectory.push_back(final);

            for (int i=0; i < n;++i) {
                k1 = stepsize * ds_dt(final);
                k2 = stepsize * ds_dt(final + (0.5 * k1));
                k3 = stepsize * ds_dt(final + (0.5 * k2));
                k4 = stepsize * ds_dt(final + k3);

                final = final + (k1 + 2*k2 + 2*k3 + k4) / (6.0);
                trajectory.push_back(final);
            }

            return trajectory;
        }

        State ds_dt(const State& s) const {
            State d;
            d << s.tail<2>(), find_geodesic_accel(s);
            return d;
        }

        int solve_and_save(const State& s0, double stepsize, double time, string save_location) const {
            ofstream geodesic;
            auto traj = RK4(s0, stepsize, time); // do not need "this." or anything :)

            geodesic.open(save_location, ios::out);
            if (!geodesic.is_open()) {
                cerr << "could not open / create torus geodesic csv" << endl;
                return 1;
            }
            geodesic << setprecision(10);
            geodesic << "u,v,x,y,z" << endl;
            for (const State& s : traj) {
                Vec3 p = get_value(s(0), s(1));
                geodesic << s(0) << "," << s(1) << ","
                         << p.x() << "," << p.y() << "," << p.z() << "\n";
                }

            geodesic.close();
            return 0;
        }

    private:
        Parameterization x_;
        double h_ = 1e-5;
};


struct Shape {
    Surface::Parameterization parameterization;
    State s0;
    double time;
};

int main() {

    const double R = 3.0, r = 1.0;

const map<string, Shape> shapes = {
    {"sphere", {[](double u, double v) {
        return Vec3(sin(v) * cos(u), sin(v) * sin(u), cos(v));
    }, State(0.0, 1.0, 1.0, 1.0), 20.0}},

    {"torus", {[R, r](double u, double v) {
        return Vec3((R + r * cos(v)) * cos(u),
                    (R + r * cos(v)) * sin(u),
                    r * sin(v));
    }, State(0.0, 1.0, 1.0, 1.0), 20.0}},

    {"catenoid", {[](double u, double v) {
        return Vec3(cosh(v) * cos(u), cosh(v) * sin(u), v);
    }, State(0.0, 0.5, 1.0, 0.3), 1.5}},

    {"helicoid", {[](double u, double v) {
        return Vec3(sinh(v) * cos(u), sinh(v) * sin(u), u);
    }, State(1.0, 1.0, 1.0, 0.3), 10.0}},

    {"bump", {[](double u, double v) {
        return Vec3(u, v, exp(-(u * u + v * v)));
    }, State(-1.5, 0.0, 1.0, 0.2), 3.0}},
};

    for (const auto& [name, shape] : shapes) {
        Surface surface(shape.parameterization);
        surface.solve_and_save(shape.s0, 0.001, shape.time, "../data/" + name + ".csv");
    }

    return 0;
}