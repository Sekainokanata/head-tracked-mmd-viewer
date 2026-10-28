#version 330
// 輪郭線: 裏面を法線方向へ画面上で一定ピクセルだけ押し出す
uniform mat4 u_proj;
uniform mat4 u_view;
uniform mat4 u_model;
uniform vec2 u_viewport;
uniform float u_edge_px;
in vec3 in_pos;
in vec3 in_normal;
in float in_edge;
out vec3 v_world;
void main() {
    vec4 w = u_model * vec4(in_pos, 1.0);
    vec3 n = normalize(mat3(u_model) * in_normal);
    mat4 vp = u_proj * u_view;
    vec4 p = vp * w;
    vec4 q = vp * vec4(w.xyz + n, 1.0);
    vec2 d = (q.xy / q.w - p.xy / p.w) * u_viewport;   // ピクセル単位の向き
    float len = length(d);
    if (len > 1e-6) {
        p.xy += (d / len) * (u_edge_px * in_edge) * 2.0 / u_viewport * p.w;
    }
    v_world = w.xyz;
    gl_Position = p;
}
