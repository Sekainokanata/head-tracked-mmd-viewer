#version 330
// MMD 風シェーディング: 基本色 × テクスチャ → スフィア → トゥーン → スペキュラ → フォグ
uniform vec4 u_diffuse;
uniform vec3 u_ambient;
uniform vec3 u_specular;
uniform float u_spec_power;
uniform vec3 u_light_dir;
uniform vec3 u_light_color;
uniform vec3 u_eye;
uniform sampler2D u_tex;
uniform sampler2D u_sphere;
uniform sampler2D u_toon;
uniform int u_use_tex;
uniform int u_sphere_mode;   // 0 = なし, 1 = 乗算 (.sph), 2 = 加算 (.spa)
uniform vec3 u_bg;
uniform float u_fog;
uniform float u_fog_depth;
in vec3 v_world;
in vec3 v_normal;
in vec3 v_view_normal;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 n = normalize(v_normal);
    vec3 vn = normalize(v_view_normal);
    if (!gl_FrontFacing) { n = -n; vn = -vn; }
    vec3 l = normalize(u_light_dir);
    float ndl = dot(n, l);

    vec4 color = vec4(clamp(u_ambient + u_diffuse.rgb * u_light_color, 0.0, 1.0), u_diffuse.a);
    if (u_use_tex == 1) color *= texture(u_tex, v_uv);
    if (u_sphere_mode != 0) {
        vec3 s = texture(u_sphere, vec2(vn.x * 0.5 + 0.5, 0.5 - vn.y * 0.5)).rgb;
        if (u_sphere_mode == 1) color.rgb *= s; else color.rgb += s;
    }
    // トゥーンテクスチャは上が明るい側。画像の上端を v = 0 として転送している
    color.rgb *= texture(u_toon, vec2(0.5, clamp(0.5 - ndl * 0.5, 0.0, 1.0))).rgb;
    if (u_spec_power > 0.0) {
        vec3 h = normalize(l + normalize(u_eye - v_world));
        color.rgb += u_specular * u_light_color * pow(max(dot(n, h), 0.0), u_spec_power);
    }
    if (color.a < 0.004) discard;
    float f = u_fog * clamp(-v_world.z / u_fog_depth, 0.0, 1.0);
    f_color = vec4(mix(color.rgb, u_bg, f), color.a);
}
