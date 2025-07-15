#version 330

in vec3 frag_pos;
in vec3 frag_normal;

out vec4 frag_color;

uniform vec3 u_camera_pos;
uniform vec3 u_light_pos;
uniform float u_specular_power;

void main() {
    vec3 normal = normalize(frag_normal);
    vec3 light_dir = normalize(u_light_pos - frag_pos);
    vec3 view_dir = normalize(u_camera_pos - frag_pos);
    vec3 halfway = normalize(light_dir + view_dir);

    // Base lighting components
    float diff = max(dot(normal, light_dir), 0.0);
    float spec = pow(max(dot(normal, halfway), 0.0), u_specular_power);

    // Estimate roughness from normal deviation
    float roughness = 1.0 - dot(normal, vec3(0, 1.0, 0)); // 0 = smooth, 1 = tilted

    // Reduce specular intensity and power if surface is rough
    float specular_intensity = mix(1.0, 0.2, roughness);      // weaker spec on rough
    float specular_power = mix(u_specular_power, 8.0, roughness); // blurrier spec

    spec = pow(max(dot(normal, halfway), 0.0), specular_power) * specular_intensity;

    vec3 ambient = vec3(0.05);
    vec3 diffuse = vec3(0.0) * diff;
    vec3 specular = vec3(1.0, 1.0, 1.0) * spec;

    vec3 result = ambient + diffuse + specular;
    frag_color = vec4(result, 1.0);
}
