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

        # static plane shaders
        self.setup_static_plane_shader()
        self.static_plane_vao = self.ctx.vertex_array(
            self.static_plane_program,
            [(vbo, '3f', 'in_position'), (nbo, '3f', 'in_normal')],
            index_buffer=ibo
        )

        # grid lines setup
        self.setup_grid_lines()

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

    def setup_grid_lines(self):
        """Setup grid lines for the plane with anaglyph support"""
        # Generate grid line geometry
        grid_vertices, grid_indices = self.generate_grid_lines()

        # Create buffers
        grid_vbo = self.ctx.buffer(grid_vertices.tobytes())
        grid_ibo = self.ctx.buffer(grid_indices.tobytes())

        # Create shader program for grid lines
        self.grid_program = self.create_grid_shader()

        # Create VAO
        self.grid_vao = self.ctx.vertex_array(
            self.grid_program,
            [(grid_vbo, '3f', 'in_position')],
            index_buffer=grid_ibo
        )

    def generate_grid_lines(self):
        """Generate grid lines parallel and perpendicular to the streak"""
        vertices = []
        indices = []

        plane_size = 100
        line_spacing = 10  # Distance between grid lines

        # Generate lines parallel to X-axis (running along Z direction)
        for z in range(-plane_size, plane_size + 1, line_spacing):
            # Line from (-plane_size, 0, z) to (plane_size, 0, z)
            vertices.extend([-plane_size, 0.01, z])  # Slightly above plane
            vertices.extend([plane_size, 0.01, z])

        # Generate lines parallel to Z-axis (running along X direction)
        for x in range(-plane_size, plane_size + 1, line_spacing):
            # Line from (x, 0, -plane_size) to (x, 0, plane_size)
            vertices.extend([x, 0.01, -plane_size])  # Slightly above plane
            vertices.extend([x, 0.01, plane_size])

        # Create indices for lines
        vertex_count = len(vertices) // 3
        for i in range(0, vertex_count, 2):
            indices.extend([i, i + 1])

        return np.array(vertices, dtype='f4'), np.array(indices, dtype='i4')

    def create_grid_shader(self):
        #GRID LINES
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

        uniform vec3 u_color_mask;

        void main() {
            // Darker gray for grid lines
            vec3 line_color = vec3(0.85, 0.85, 0.85);
            vec3 masked_color = line_color * u_color_mask;
            frag_color = vec4(masked_color, 1.0);
        }
        """

        return self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)

    def render_grid_lines(self, eye_pos, color_mask):
        # Use same camera logic as static plane (no theta rotation)
        static_camera_pos = Vector3(eye_pos)

        # Same target positioning as static plane
        bottom_target = Vector3([0.0, 0.0, -15.0])
        top_target = Vector3([0.0, 0.0, -85.0])

        theta_factor = self.theta / (math.pi / 4)
        theta_factor = max(-1.0, min(1.0, theta_factor))

        target_pos = bottom_target + (top_target - bottom_target) * (theta_factor + 1.0) / 2.0

        # No rotation - same as static plane
        base_up = Vector3([0.0, 1.0, 0.0])
        forward = (target_pos - static_camera_pos).normalised

        rotation_angle = 0.0  # No rotation for grid lines

        cos_theta = math.cos(rotation_angle)
        sin_theta = math.sin(rotation_angle)

        up_rotated = (base_up * cos_theta +
                      forward.cross(base_up) * sin_theta +
                      forward * (forward.dot(base_up)) * (1 - cos_theta))

        # Set up matrices
        projection = Matrix44.perspective_projection(60.0, self.wnd.aspect_ratio, 0.1, 1000.0)
        view = Matrix44.look_at(
            eye=static_camera_pos,
            target=target_pos,
            up=up_rotated
        )
        model = Matrix44.identity()

        # Set uniforms
        self.grid_program['u_proj'].write(projection.astype('f4').tobytes())
        self.grid_program['u_view'].write(view.astype('f4').tobytes())
        self.grid_program['u_model'].write(model.astype('f4').tobytes())
        self.grid_program['u_color_mask'].value = color_mask

        # Render grid lines
        self.grid_vao.render(mode=moderngl.LINES)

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
        # same cam pos
        static_camera_pos = Vector3(self.camera_pos)

        # target pos for plane same logic
        bottom_target = Vector3([0.0, 0.0, -15.0])
        top_target = Vector3([0.0, 0.0, -85.0])

        theta_factor = self.theta / (math.pi / 4)
        theta_factor = max(-1.0, min(1.0, theta_factor))

        target_pos = bottom_target + (top_target - bottom_target) * (theta_factor + 1.0) / 2.0

        # same vector just for height adjustments
        base_up = Vector3([0.0, 1.0, 0.0])
        forward = (target_pos - static_camera_pos).normalised

        # need the same theta somehow
        rotation_angle = 0.0

        cos_theta = math.cos(rotation_angle)
        sin_theta = math.sin(rotation_angle)

        # rodriguez rotation
        up_rotated = (base_up * cos_theta +
                      forward.cross(base_up) * sin_theta +
                      forward * (forward.dot(base_up)) * (1 - cos_theta))

        # same params as the other one
        projection = Matrix44.perspective_projection(60.0, self.wnd.aspect_ratio, 0.1, 1000.0)
        view = Matrix44.look_at(
            eye=static_camera_pos,
            target=target_pos,
            up=up_rotated
        )
        model = Matrix44.identity()

        # uniforms
        self.static_plane_program['u_proj'].write(projection.astype('f4').tobytes())
        self.static_plane_program['u_view'].write(view.astype('f4').tobytes())
        self.static_plane_program['u_model'].write(model.astype('f4').tobytes())

        # render plane
        self.static_plane_vao.render()

    def get_eye_positions(self):
        # normal vectors
        forward = Vector3([0.0, 0.0, -15.0]) - Vector3(self.camera_pos)
        forward = forward.normalised
        up = Vector3([0.0, 1.0, 0.0])
        right = up.cross(forward).normalised

        # eye pos
        left_eye = self.camera_pos + right * (self.eye_separation / 2)
        right_eye = self.camera_pos - right * (self.eye_separation / 2)

        return left_eye, right_eye

    def render_eye(self, eye_pos, color_mask, time, is_left_eye=True):
        light_pos = (0.0, 10.0, -100.0)  # fixed point

        bottom_target = Vector3([0.0, 0.0, -15.0])
        top_target = Vector3([0.0, 0.0, -85.0])

        # need for shifting of plane so top is the same
        theta_factor = self.theta / (math.pi / 4)  # Normalize
        theta_factor = max(-1.0, min(1.0, theta_factor))  # Clamp

        # change based on theta
        target_pos = bottom_target + (top_target - bottom_target) * (theta_factor + 1.0) / 2.0

        # get up vec
        base_up = Vector3([0.0, 1.0, 0.0])
        forward = (target_pos - Vector3(eye_pos)).normalised

        rotation_angle = -self.theta if is_left_eye else self.theta

        # rot matrix
        cos_theta = math.cos(rotation_angle)
        sin_theta = math.sin(rotation_angle)

        # rodriguez rot
        up_rotated = (base_up * cos_theta +
                      forward.cross(base_up) * sin_theta +
                      forward * (forward.dot(base_up)) * (1 - cos_theta))

        # matrices
        projection = Matrix44.perspective_projection(60.0, self.wnd.aspect_ratio, 0.1, 1000.0)
        view = Matrix44.look_at(
            eye=Vector3(eye_pos),
            target=target_pos,  # from pos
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
        light_circle_pos = (0.0, 10.0, -100.0)  # Previously: 15.0 + light_y_offset * 0.5, now fixed at lowest point
        light_model = Matrix44.from_translation(light_circle_pos)

        self.light_program['u_proj'].write(projection.astype('f4').tobytes())
        self.light_program['u_view'].write(view.astype('f4').tobytes())
        self.light_program['u_model'].write(light_model.astype('f4').tobytes())
        self.light_program['u_light_color'].value = (1.0, 1.0, 1.0)
        self.light_program['u_color_mask'].value = color_mask

        self.light_vao.render()

    def on_render(self, time: float, frame_time: float):
        self.ctx.clear(0.0, 0.0, 0.0)

        # static plane first
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.color_mask = (True, True, True, True)  # Full color

        self.render_static_plane()

        # FIRST ANAGLYPH PASS: Grid lines only
        self.ctx.enable(moderngl.BLEND)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE

        left_eye, right_eye = self.get_eye_positions()

        # LEFT EYE grid lines in RED
        self.ctx.color_mask = (True, False, False, True)
        self.render_grid_lines(left_eye, (1.0, 0.0, 0.0))

        # RIGHT EYE grid lines in CYAN
        self.ctx.color_mask = (False, True, True, True)
        self.render_grid_lines(right_eye, (0.0, 1.0, 1.0))

        # SECOND ANAGLYPH PASS: Theta rotation and streak with plane/light source
        # Reset for second anaglyph pass
        self.ctx.enable(moderngl.BLEND)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE

        # LEFT EYE streak in RED
        self.ctx.color_mask = (True, False, False, True)
        self.render_eye(left_eye, (1.0, 0.0, 0.0), time, is_left_eye=True)

        # RIGHT EYE streak in CYAN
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