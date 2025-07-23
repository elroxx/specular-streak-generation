import moderngl
import moderngl_window as mglw
from pyrr import Matrix44, Vector3
import numpy as np
import math


class SpecularStreakScene(mglw.WindowConfig):
    gl_version = (3, 3)
    title = "Anaglyph 3D Specular Streak Demo"
    window_size = (1280, 720)
    resource_dir = '.'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.camera_pos = np.array([0.0, 5.0, 0.0], dtype='f4')

        # Anaglyph
        self.eye_separation = 0.15  # iipd
        self.theta = 0.0  # rotation angle around z-axis

        # plane config
        plane_size = 100
        grid_width = 200  # x-axis
        grid_height = 200  # z-xais

        # gen plane
        vertices, normals, indices = self.generate_plane_grid(
            plane_size, grid_width, grid_height
        )

        vbo = self.ctx.buffer(vertices.tobytes())
        nbo = self.ctx.buffer(normals.tobytes())
        ibo = self.ctx.buffer(indices.tobytes())

        self.program = self.load_program(
            vertex_shader='plane.vert',
            fragment_shader='plane.frag'
        )

        self.vao = self.ctx.vertex_array(
            self.program,
            [(vbo, '3f', 'in_position'), (nbo, '3f', 'in_normal')],
            index_buffer=ibo
        )

        # Create separate shader and VAO for the static gray plane
        self.setup_static_plane_shader()
        self.static_plane_vao = self.ctx.vertex_array(
            self.static_plane_program,
            [(vbo, '3f', 'in_position'), (nbo, '3f', 'in_normal')],
            index_buffer=ibo
        )

        # light circle
        self.setup_light_circle()

        self.ctx.disable(moderngl.CULL_FACE)

        # need blending?? unsure tho
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        print(f"Generated plane with {len(vertices) // 3} vertices and {len(indices) // 3} triangles")
        print("Anaglyph 3D enabled - use red/cyan glasses for best effect")
        print("Controls:")
        print("  +/- or Left/Right arrows: Adjust eye separation")
        print("  Up/Down arrows: Rotate up vectors of eyes")
        print("  R: Reset rotation to 0")

    def setup_static_plane_shader(self):
        vertex_shader = """
        #version 330

        in vec3 in_position;
        in vec3 in_normal;

        uniform mat4 u_proj;
        uniform mat4 u_view;
        uniform mat4 u_model;

        out vec3 frag_normal;

        void main() {
            gl_Position = u_proj * u_view * u_model * vec4(in_position, 1.0);
            frag_normal = normalize((u_model * vec4(in_normal, 0.0)).xyz);
        }
        """

        fragment_shader = """
        #version 330

        in vec3 frag_normal;
        out vec4 frag_color;

        void main() {
            // Simple gray color with basic lighting
            vec3 light_dir = normalize(vec3(0.0, 1.0, 0.5));
            float ndotl = max(0.2, dot(frag_normal, light_dir));
            vec3 gray_color = vec3(0.1, 0.1, 0.1) * ndotl;
            frag_color = vec4(gray_color, 1.0);
        }
        """

        self.static_plane_program = self.ctx.program(
            vertex_shader=vertex_shader,
            fragment_shader=fragment_shader
        )

    def setup_light_circle(self):
        # gen geo
        circle_vertices, circle_indices = self.generate_circle(radius=1.0, segments=32)

        # buffers
        circle_vbo = self.ctx.buffer(circle_vertices.tobytes())
        circle_ibo = self.ctx.buffer(circle_indices.tobytes())

        # shader for circle
        self.light_program = self.create_light_shader()

        # vao for circle
        self.light_vao = self.ctx.vertex_array(
            self.light_program,
            [(circle_vbo, '3f', 'in_position')],
            index_buffer=circle_ibo
        )

    def generate_circle(self, radius=1.0, segments=32):
        vertices = [0.0, 0.0, 0.0]  # center
        indices = []

        # GEN VERTEX for circle
        for i in range(segments):
            angle = 2.0 * math.pi * i / segments
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            vertices.extend([x, y, 0.0])

        # Generate triangles (fan from center)
        for i in range(segments):
            next_i = (i + 1) % segments
            indices.extend([0, i + 1, next_i + 1])

        return np.array(vertices, dtype='f4'), np.array(indices, dtype='i4')

    def create_light_shader(self):
        # LIGHT SHADER FOR MY CIRCLE WITH ANAGLYPH SUPPORT
        vertex_shader = """
        #version 330

        in vec3 in_position;

        uniform mat4 u_proj;
        uniform mat4 u_view;
        uniform mat4 u_model;

        void main() {
            gl_Position = u_proj * u_view * u_model * vec4(in_position, 1.0);
        }
        """

        fragment_shader = """
        #version 330

        out vec4 frag_color;

        uniform vec3 u_light_color;
        uniform vec3 u_color_mask;

        void main() {
            vec3 masked_color = u_light_color * u_color_mask;
            frag_color = vec4(masked_color, 1.0);
        }
        """

        return self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)

    def generate_plane_grid(self, size, width_segments, height_segments):
        vertices = []
        indices = []

        # Control the roughness amount
        roughness_strength = 0.05  # 0.05  # ROUGHNESS

        # gen vertex
        for i in range(height_segments + 1):
            for j in range(width_segments + 1):
                # get base pos
                x = (j / width_segments) * 2 * size - size
                z = (i / height_segments) * 2 * size - size

                # height variation
                y = np.random.uniform(-roughness_strength, roughness_strength)

                vertices.extend([x, y, z])

        # gen triangle indEX
        for i in range(height_segments):
            for j in range(width_segments):
                # vertex index
                top_left = i * (width_segments + 1) + j
                top_right = top_left + 1
                bottom_left = (i + 1) * (width_segments + 1) + j
                bottom_right = bottom_left + 1

                # two triangles per quad
                indices.extend([top_left, bottom_left, top_right])
                indices.extend([top_right, bottom_left, bottom_right])

        vertices_array = np.array(vertices, dtype='f4').reshape(-1, 3)
        indices_array = np.array(indices, dtype='i4')

        # normals for geo
        normals = self.calculate_normals(vertices_array, indices_array)

        return (
            vertices_array.flatten(),
            normals.flatten(),
            indices_array
        )

    def calculate_normals(self, vertices, indices):
        num_vertices = len(vertices)
        normals = np.zeros((num_vertices, 3), dtype='f4')

        for i in range(0, len(indices), 3):
            v0_idx, v1_idx, v2_idx = indices[i], indices[i + 1], indices[i + 2]
            v0, v1, v2 = vertices[v0_idx], vertices[v1_idx], vertices[v2_idx]

            edge1 = v1 - v0
            edge2 = v2 - v0

            face_normal = np.cross(edge1, edge2)

            # normalize
            length = np.linalg.norm(face_normal)
            if length > 0:
                face_normal = face_normal / length

            # normals
            normals[v0_idx] += face_normal
            normals[v1_idx] += face_normal
            normals[v2_idx] += face_normal

        for i in range(num_vertices):
            length = np.linalg.norm(normals[i])
            if length > 0:
                normals[i] = normals[i] / length
            else:
                normals[i] = [0.0, 1.0, 0.0]  # base normals otherwise

        return normals

    def render_static_plane(self):
        #gray plane
        static_camera_pos = Vector3([0.0, 5.0, 0.0])
        static_target = Vector3([0.0, 0.0, -15.0])
        static_up = Vector3([0.0, 1.0, 0.0])

        # fixed patrix
        projection = Matrix44.perspective_projection(60.0, self.wnd.aspect_ratio, 0.1, 1000.0)
        view = Matrix44.look_at(
            eye=static_camera_pos,
            target=static_target,
            up=static_up
        )
        model = Matrix44.identity()

        # Set uniforms for static plane
        self.static_plane_program['u_proj'].write(projection.astype('f4').tobytes())
        self.static_plane_program['u_view'].write(view.astype('f4').tobytes())
        self.static_plane_program['u_model'].write(model.astype('f4').tobytes())

        # Render the static plane
        self.static_plane_vao.render()

    def get_eye_positions(self):
        # Calculate camera's right vector (perpendicular to view direction)
        forward = Vector3([0.0, 0.0, -15.0]) - Vector3(self.camera_pos)
        forward = forward.normalised
        up = Vector3([0.0, 1.0, 0.0])
        right = up.cross(forward).normalised

        # Calculate eye positions (no rotation of positions, just separation)
        left_eye = self.camera_pos - right * (self.eye_separation / 2)
        right_eye = self.camera_pos + right * (self.eye_separation / 2)

        return left_eye, right_eye

    def render_eye(self, eye_pos, color_mask, time, is_left_eye=True):
        # Fixed light position at lowest point in trajectory (no animation)
        light_pos = (0.0, 10.0, -100.0)  # Previously: 30.0 + light_y_offset, now fixed at lowest point

        # Calculate target position based on theta to move convergence along the streak
        # Define the bottom and top of the specular streak
        bottom_target = Vector3([0.0, 0.0, -15.0])  # Current convergence point (bottom of streak)
        top_target = Vector3([0.0, 0.0, -85.0])  # Top of streak (closer to light source)

        # Map theta to move convergence point along the streak
        # Positive theta moves towards top, negative theta moves towards bottom
        theta_factor = self.theta / (math.pi / 4)  # Normalize to reasonable range
        theta_factor = max(-1.0, min(1.0, theta_factor))  # Clamp between -1 and 1

        # Interpolate target position based on theta
        target_pos = bottom_target + (top_target - bottom_target) * (theta_factor + 1.0) / 2.0

        # Calculate rotated up vector for each eye
        base_up = Vector3([0.0, 1.0, 0.0])
        forward = (target_pos - Vector3(eye_pos)).normalised

        # Rotate up vector around the forward direction (viewing direction)
        # Left eye rotates by -theta, right eye rotates by +theta
        rotation_angle = -self.theta if is_left_eye else self.theta

        # Create rotation matrix around the forward axis
        cos_theta = math.cos(rotation_angle)
        sin_theta = math.sin(rotation_angle)

        # Rodriguez rotation formula to rotate up vector around forward axis
        up_rotated = (base_up * cos_theta +
                      forward.cross(base_up) * sin_theta +
                      forward * (forward.dot(base_up)) * (1 - cos_theta))

        # matrices
        projection = Matrix44.perspective_projection(60.0, self.wnd.aspect_ratio, 0.1, 1000.0)
        view = Matrix44.look_at(
            eye=Vector3(eye_pos),
            target=target_pos,  # Now using the calculated target position
            up=up_rotated
        )

        # render plane with specular effect (this will be the anaglyph version)
        model = Matrix44.identity()
        self.program['u_proj'].write(projection.astype('f4').tobytes())
        self.program['u_view'].write(view.astype('f4').tobytes())
        self.program['u_model'].write(model.astype('f4').tobytes())
        self.program['u_camera_pos'].value = tuple(eye_pos)
        self.program['u_light_pos'].value = light_pos
        self.program['u_specular_power'].value = 400.0
        self.program['u_color_mask'].value = color_mask

        self.vao.render()

        # Fixed light circle position (no animation)
        light_circle_pos = (0.0, 5.0, -100.0)  # Previously: 15.0 + light_y_offset * 0.5, now fixed at lowest point
        light_model = Matrix44.from_translation(light_circle_pos)

        self.light_program['u_proj'].write(projection.astype('f4').tobytes())
        self.light_program['u_view'].write(view.astype('f4').tobytes())
        self.light_program['u_model'].write(light_model.astype('f4').tobytes())
        self.light_program['u_light_color'].value = (1.0, 1.0, 1.0)
        self.light_program['u_color_mask'].value = color_mask

        self.light_vao.render()

    def on_render(self, time: float, frame_time: float):
        self.ctx.clear(0.0, 0.0, 0.0)

        # First, render the static gray plane with normal blending and depth testing
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.color_mask = (True, True, True, True)  # Full color

        self.render_static_plane()

        # Then render the anaglyph effect on top
        self.ctx.enable(moderngl.BLEND)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE

        left_eye, right_eye = self.get_eye_positions()

        # LEFT EYE in RED
        self.ctx.color_mask = (True, False, False, True)
        self.render_eye(left_eye, (1.0, 0.0, 0.0), time, is_left_eye=True)

        # RIGHT EYE in CYAN
        self.ctx.color_mask = (False, True, True, True)
        self.render_eye(right_eye, (0.0, 1.0, 1.0), time, is_left_eye=False)

        self.ctx.color_mask = (True, True, True, True)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def on_key_event(self, key, action, modifiers):
        if action == self.wnd.keys.ACTION_PRESS:
            if key == self.wnd.keys.EQUAL or key == self.wnd.keys.LEFT:  # + key
                self.eye_separation += 0.1
                print(f"Eye separation: {self.eye_separation:.1f}")
            elif key == self.wnd.keys.MINUS or key == self.wnd.keys.RIGHT:  # - key
                self.eye_separation = max(0.1, self.eye_separation - 0.1)
                print(f"Eye separation: {self.eye_separation:.1f}")
            elif key == self.wnd.keys.UP:  # Up arrow - increase theta
                self.theta += 0.02
                print(f"Up vector rotation: {self.theta:.2f} radians ({math.degrees(self.theta):.1f} degrees)")
            elif key == self.wnd.keys.DOWN:  # Down arrow - decrease theta
                self.theta -= 0.02
                print(f"Up vector rotation: {self.theta:.2f} radians ({math.degrees(self.theta):.1f} degrees)")
            elif key == self.wnd.keys.R:  # R key - reset theta
                self.theta = 0.0
                print("Up vector rotation reset to 0")


if __name__ == '__main__':
    mglw.run_window_config(SpecularStreakScene)