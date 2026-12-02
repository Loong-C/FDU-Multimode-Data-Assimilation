// Optional batch RK4 kernel; arithmetic order follows bvp_flight.integrate.
// Compiled without fast-math or fused contraction for numerical comparisons.
#include <cmath>
#include <cstddef>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

static void rhs(const double* s, double k, double* out) {
    const double norm = std::sqrt(s[3]*s[3]+s[4]*s[4]+s[5]*s[5]);
    const double drag = -k*norm;
    for (int j=0; j<3; ++j) {
        out[j] = s[j+3];
        out[j+3] = drag*s[j+3];
    }
    out[5] -= 9.81;
}

extern "C" EXPORT int bvp_integrate(const double* velocities, const double* durations,
                                     const double* drag, int n, int count, double* output) {
    if (n<=0 || count<=0) return 1;
    for (int j=0; j<n; ++j) {
        double* s = output+6*j;
        for (int a=0; a<3; ++a) { s[a]=0.; s[a+3]=velocities[3*j+a]; }
    }
    for (int i=0; i<count; ++i) {
        for (int j=0; j<n; ++j) {
            const double* s=output+(static_cast<std::size_t>(i)*n+j)*6;
            double* next=output+(static_cast<std::size_t>(i+1)*n+j)*6;
            const double h=durations[j]/count;
            double a[6], b[6], c[6], d[6], tmp[6];
            rhs(s,drag[j],a);
            for (int q=0;q<6;++q) tmp[q]=s[q]+(.5*h)*a[q];
            rhs(tmp,drag[j],b);
            for (int q=0;q<6;++q) tmp[q]=s[q]+(.5*h)*b[q];
            rhs(tmp,drag[j],c);
            for (int q=0;q<6;++q) tmp[q]=s[q]+h*c[q];
            rhs(tmp,drag[j],d);
            for (int q=0;q<6;++q) next[q]=s[q]+h*(a[q]+2*b[q]+2*c[q]+d[q])/6.;
        }
    }
    return 0;
}
