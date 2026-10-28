#version 330
uniform vec4 u_edge_color;
uniform vec3 u_bg;
uniform float u_fog;
uniform float u_fog_depth;
in vec3 v_world;
out vec4 f_color;
void main() {
    float f = u_fog * clamp(-v_world.z / u_fog_depth, 0.0, 1.0);
    f_color = vec4(mix(u_edge_color.rgb, u_bg, f), u_edge_color.a);
}
