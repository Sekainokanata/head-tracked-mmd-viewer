#version 330
uniform mat4 u_proj;
uniform mat4 u_view;
uniform mat4 u_model;
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
out vec3 v_world;
out vec3 v_normal;
out vec3 v_view_normal;
out vec2 v_uv;
void main() {
    vec4 w = u_model * vec4(in_pos, 1.0);
    v_world = w.xyz;
    v_normal = normalize(mat3(u_model) * in_normal);
    v_view_normal = mat3(u_view) * v_normal;
    v_uv = in_uv;
    gl_Position = u_proj * u_view * w;
}
