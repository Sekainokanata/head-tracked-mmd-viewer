#version 330
// 床の丸影
uniform mat4 u_proj;
uniform mat4 u_view;
in vec3 in_pos;
in vec2 in_uv;
out vec2 v_uv;
out vec3 v_world;
void main() {
    v_uv = in_uv;
    v_world = in_pos;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
