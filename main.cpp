#include <iostream>
#include <iomanip>
#include <cmath>
#include <fstream>
#include <Eigen/Dense>
#include <vector>
#include <functional>

using namespace std;

using Vec3 = Eigen::Vector3d; // same thing as type Type = ExistingType;
using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;
using State = Eigen::Vector4d;



class Surface {
    public:
        using Parameterization = std::function<Vec3(double, double)>;

        explicit Surface(Parameterization x) : x_(std::move(x)) {}

        Vec3 getValue(double u, double v) const { return x_(u,v); }

        Vec3 dxdu(double u, double v) const {
            return (x_(u + h_, v) - x_(u - h_, v)) / (2 * h_);
        }

        Vec3 dxdv(double u, double v) const {
            return (x_(u, v + h_) - x_(u, v - h_)) / (2 * h_);
        }

        Mat2 metric(double u, double v) const {
            Vec3 a = dxdu(u,v), b = dxdv(u, v);
            Mat2 g;
            g << a.dot(a), a.dot(b),
                 a.dot(b), b.dot(b);
            return g;
        }
        
        Vec2 findGeodesicAccleration(const State& initialConditions) const {
            // get position and velocity
            Vec2 geodesicEquations;
            double u = initialConditions(0);
            double v = initialConditions(1);
            double udot = initialConditions(2);
            double vdot = initialConditions(3);

            Mat2 riemannianMetric = metric(u, v);
            Mat2 riemannianMetricU = (metric(u + h_, v) - metric(u - h_, v)) / (2 * h_);
            Mat2 riemannianMetricV = (metric(u, v + h_) - metric(u, v - h_)) / (2 * h_);
            double eu = riemannianMetricU(0,0);
            double fu = riemannianMetricU(0,1);
            double gu = riemannianMetricU(1,1);
            double ev = riemannianMetricV(0,0);
            double fv = riemannianMetricV(0,1);
            double gv = riemannianMetricV(1,1);
            geodesicEquations << (0.5 * ((eu * pow(udot, 2)) + (2 * fu * udot * vdot) + (gu * pow(vdot, 2)))) - ((eu * udot + ev * vdot) * udot) - ((fu * udot + fv * vdot) * vdot),
                                 (0.5 * ((ev * pow(udot, 2)) + (2 * fv * udot * vdot) + (gv * pow(vdot, 2)))) - ((fu * udot + fv * vdot) * udot) - ((gu * udot + gv * vdot) * vdot);
            
            return riemannianMetric.ldlt().solve(geodesicEquations);
        }

        std::vector<State> RK4(const State& s0, double stepsize, double time) const {
            int n = (int)(time / stepsize);
            std::vector<State> trajectory;
            State k1, k2, k3, k4;

            State final = s0;
            trajectory.push_back(final);

            for (int i=0; i<=n;++i) {
                k1 = stepsize * dsdt(final);
                k2 = stepsize * dsdt(final + (0.5 * k1));
                k3 = stepsize * dsdt(final + (0.5 * k2));
                k4 = stepsize * dsdt(final + k3);

                final = final + (k1 + 2*k2 + 2*k3 + k4) / (6.0);
                trajectory.push_back(final);
            }

            return trajectory;
        }

        State dsdt(const State& s) const {
            State d;
            d << s.tail<2>(), findGeodesicAccleration(s);
            return d;
        }

    private:
        Parameterization x_;
        double h_ = 1e-5;
};

int main() {

    Surface sphere([](double u, double v) {
    return Vec3(std::sin(v) * std::cos(u),
                    std::sin(v) * std::sin(u),
                    std::cos(v)); // metric is [sin^2v 0; 0 1]
});

    State s0;
    s0 << 0.0, M_PI / 2, 1.0, 0.0;
    auto traj = sphere.RK4(s0, 0.001, 2 * M_PI);
    cout << traj.back() << endl;
    cout << "position on surface: " << sphere.getValue(traj.back()[0], traj.back()[1]);
    
    // fstream ->  includes read(ios::in), write (ios::out), append (ios::app) modes.
    // ofsteam -> write only
    // ifstream -> read only
    ofstream geodesic;
    geodesic.open("geodesic.csv", ios::out);

    if (!geodesic.is_open()) {
        cerr << "could not open / create geodesic csv" << endl;
        return 1;
    }

    geodesic << setprecision(10);
    geodesic << "u,v,x,y,z" << endl;
    for (const State& s : traj) {
        Vec3 p = sphere.getValue(s(0), s(1));
        geodesic << s(0) << "," << s(1) << ","
             << p.x() << "," << p.y() << "," << p.z() << "\n";
    }
    geodesic.close(); 
    return 0;
}