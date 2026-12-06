#include <iostream>
#include <iomanip>
#include <cmath>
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

int main() {

    Surface sphere([](double u, double v) {
    return Vec3(sin(v) * cos(u),
                    sin(v) * sin(u),
                    cos(v)); // metric is [sin^2v 0; 0 1]
});

    const double R = 3.0,r = 1.0;
    Surface torus([R, r](double u, double v) { // do not need to give types to R and r :)
        return Vec3((R + (r * cos(v))) * cos(u),
                    (R + (r * cos(v))) * sin(u),
                    r * sin(v));
    });

    Surface cone([](double u, double v) {
        return Vec3(u *  cos(v),
                    u * sin(v),
                    u);
    });

    Surface cylinder([r](double u, double v) {
        return Vec3(r * sin(u),
                     r * cos(u),
                     v);
    }); 
    
    State s0;
    s0 << 0.0, 1.0, 1.0, 1.0;

    sphere.solve_and_save(s0, 0.001, 2 * M_PI, "../data/sphere.csv");
    torus.solve_and_save(s0, 0.001, 20.0, "../data/torus.csv");

    return 0;
}