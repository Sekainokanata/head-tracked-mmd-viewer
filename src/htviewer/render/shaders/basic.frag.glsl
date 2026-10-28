#version 330
uniform vec3 u_light_dir;
uniform float u_lit;
uniform float u_alpha;
uniform vec3 u_tint;
uniform vec3 u_bg;
uniform float u_fog;
uniform float u_fog_depth;
in vec3 v_world;
in vec3 v_normal;
in vec3 v_color;
out vec4 f_color;
void main() {
    vec3 c = v_color * u_tint;
    if (u_lit > 0.5) {
        float d = max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0);
        c *= 0.45 + 0.55 * d;
    }
    float f = u_fog * clamp(-v_world.z / u_fog_depth, 0.0, 1.0);
    f_color = vec4(mix(c, u_bg, f), u_alpha);
}
