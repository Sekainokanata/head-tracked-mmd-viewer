#version 330
uniform float u_strength;
in vec2 v_uv;
in vec3 v_world;
out vec4 f_color;
void main() {
    float a = u_strength * (1.0 - smoothstep(0.2, 1.0, length(v_uv)));
    f_color = vec4(0.0, 0.0, 0.0, a);
}
