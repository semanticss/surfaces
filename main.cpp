#include <iostream>
#include <array>
#include <cmath>
#include <fstream>
#include <Eigen/Dense>
#include <string>
#include <iomanip>
#include <functional>

using namespace std;

using Vec3 = Eigen::Vector3d; // same thing as type Type = ExistingType;
using Vec2 = Eigen::Vector2d;
using Mat2 = Eigen::Matrix2d;
using State = Eigen::Vector4d;

class Surface{
    public:
        using Parameterization = std::function<Vec3(double, double)>; // read as 'alias for a function that returns Vec3 and takes in two doubles.'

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
        
        Vec2 findGeodesic(const State& initialConditions) const {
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

    State initialConditions;
    initialConditions << 0.3, 1.0, 1.0, 0;
    cout << sphere.metric(0.0, 3.14 / 2) << endl;
    cout << sphere.findGeodesic(initialConditions);
    
    
    return 0;
}