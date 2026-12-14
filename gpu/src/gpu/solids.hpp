#pragma once

#include <glm/glm.hpp>

#include <string_view>

namespace ff::gpu {

inline constexpr unsigned maxSolids = 8;

struct Solid {
    enum Kind : unsigned { Sphere = 0, Box = 1, Ellipsoid = 2, InverseSphere = 3 };

    glm::vec3 center{0.0f};
    float kind = float(Box);
    glm::vec3 halfExtent{0.5f};  // Outer half-extents for boxes, radii for spheres and ellipsoids.
    float rounding = 0.0f;       // Box corner radius, at most the smallest half-extent.
    glm::vec3 velocity{0.0f};    // Wall velocity in m/s.
    float albedo = 0.5f;         // Linear reflectance.

    static Solid sphere(glm::vec3 center, float radius, float albedo = 0.6f) {
        Solid s;
        s.center = center;
        s.kind = float(Sphere);
        s.halfExtent = {radius, radius, radius};
        s.albedo = albedo;
        return s;
    }
    // Solid everywhere outside the sphere: a closed spherical container.
    static Solid inverseSphere(glm::vec3 center, float radius) {
        Solid s;
        s.center = center;
        s.kind = float(InverseSphere);
        s.halfExtent = {radius, radius, radius};
        return s;
    }
    static Solid ellipsoid(glm::vec3 center, glm::vec3 radii, glm::vec3 velocity = {0, 0, 0}, float albedo = 0.5f) {
        Solid s;
        s.center = center;
        s.kind = float(Ellipsoid);
        s.halfExtent = radii;
        s.velocity = velocity;
        s.albedo = albedo;
        return s;
    }
    static Solid box(glm::vec3 center, glm::vec3 halfExtent, float rounding, glm::vec3 velocity = {0, 0, 0},
                     float albedo = 0.5f) {
        Solid s;
        s.center = center;
        s.halfExtent = halfExtent;
        s.rounding = rounding;
        s.velocity = velocity;
        s.albedo = albedo;
        return s;
    }
};
static_assert(sizeof(Solid) == 48, "Solid must match the 3 x vec4 layout in solidsWgsl");

inline constexpr std::string_view solidsWgsl = R"WGSL(
struct Solid {
  a: vec4<f32>,   // xyz center, w kind (0 sphere, 1 box, 2 ellipsoid, 3 inverse sphere)
  b: vec4<f32>,   // xyz half extents (sphere: x radius), w corner rounding
  c: vec4<f32>,   // xyz wall velocity, w albedo
}

fn solid_distance(s: Solid, p: vec3<f32>) -> f32 {
  if (s.a.w < 0.5) { return length(p - s.a.xyz) - s.b.x; }
  if (s.a.w > 2.5) { return s.b.x - length(p - s.a.xyz); }  // inverse sphere: solid outside
  if (s.a.w > 1.5) {  // Conservative step size outside the ellipsoid.
    let k = (p - s.a.xyz) / s.b.xyz;
    return (length(k) - 1.0) * min(s.b.x, min(s.b.y, s.b.z));
  }
  let r = s.b.w;
  let q = abs(p - s.a.xyz) - (s.b.xyz - vec3<f32>(r));
  return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}
)WGSL";

}  // namespace ff::gpu
