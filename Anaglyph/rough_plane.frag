#version 330

in vec3 frag_pos;
in vec3 frag_normal;

out vec4 frag_color;

uniform vec3 u_camera_pos;
uniform vec3 u_light_pos;
uniform float u_specular_power;
uniform vec3 u_color_mask;  // New uniform for anaglyph color masking

void main() {
    vec3 normal = normalize(frag_normal);
    vec3 light_dir = normalize(u_light_pos - frag_pos);
    vec3 view_dir = normalize(u_camera_pos - frag_pos);
    vec3 halfway = normalize(light_dir + view_dir);

    float diff = max(dot(normal, light_dir), 0.0);
    float spec = pow(max(dot(normal, halfway), 0.0), u_specular_power);


    vec3 ambient = vec3(0);
    vec3 diffuse = vec3(0.25, 0.25, 0.25) * diff;  // removed diffuse 0.25, 0.25, 0.25 for the rough one
    vec3 specular = vec3(1.0, 1.0, 1.0) * spec;

    vec3 result = ambient + diffuse + specular;

    // Apply color mask for anaglyph effect
    vec3 masked_result = result * u_color_mask;

    frag_color = vec4(masked_result, 1.0);
}