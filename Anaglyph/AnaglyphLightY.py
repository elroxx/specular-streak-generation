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

        # Anaglyph settings
        self.eye_separation = 0.5  # Distance between left and right eyes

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

        # light circle
        self.setup_light_circle()

        self.ctx.disable(moderngl.CULL_FACE)

        print(f"Generated plane with {len(vertices) // 3} vertices and {len(indices) // 3} triangles")
        print("Anaglyph 3D enabled - use red/cyan glasses for best effect")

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
        roughness_strength = 0.05  # ROUGHNESS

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

    def get_eye_positions(self):
        """Calculate left and right eye positions based on current camera position"""
        # Calculate camera's right vector (perpendicular to view direction)
        forward = Vector3([0.0, 0.0, -15.0]) - Vector3(self.camera_pos)
        forward = forward.normalised
        up = Vector3([0.0, 1.0, 0.0])
        right = up.cross(forward).normalised

        # Calculate eye positions
        left_eye = self.camera_pos - right * (self.eye_separation / 2)
        right_eye = self.camera_pos + right * (self.eye_separation / 2)

        return left_eye, right_eye

    def render_eye(self, eye_pos, color_mask, time):
        """Render the scene for one eye with given color mask"""
        # light pos
        light_y_offset = 20.0 * math.sin(time * 0.5)
        light_pos = (0.0, 30.0 + light_y_offset, -100.0)

        # matrices
        projection = Matrix44.perspective_projection(60.0, self.wnd.aspect_ratio, 0.1, 1000.0)
        view = Matrix44.look_at(
            eye=Vector3(eye_pos),
            target=Vector3([0.0, 0.0, -15.0]),
            up=Vector3([0.0, 1.0, 0.0])
        )

        # render plane
        model = Matrix44.identity()
        self.program['u_proj'].write(projection.astype('f4').tobytes())
        self.program['u_view'].write(view.astype('f4').tobytes())
        self.program['u_model'].write(model.astype('f4').tobytes())
        self.program['u_camera_pos'].value = tuple(eye_pos)
        self.program['u_light_pos'].value = light_pos
        self.program['u_specular_power'].value = 400.0
        self.program['u_color_mask'].value = color_mask

        self.vao.render()

        # render light circle
        light_circle_pos = (0.0, 15.0 + light_y_offset * 0.5, -100.0)
        light_model = Matrix44.from_translation(light_circle_pos)

        self.light_program['u_proj'].write(projection.astype('f4').tobytes())
        self.light_program['u_view'].write(view.astype('f4').tobytes())
        self.light_program['u_model'].write(light_model.astype('f4').tobytes())
        self.light_program['u_light_color'].value = (1.0, 1.0, 1.0)
        self.light_program['u_color_mask'].value = color_mask

        self.light_vao.render()

    def on_render(self, time: float, frame_time: float):
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.clear(0.0, 0.0, 0.0)  # Clear to black for anaglyph

        # Get left and right eye positions
        left_eye, right_eye = self.get_eye_positions()

        # RENDER LEFT EYE (RED CHANNEL ONLY)
        # Disable blending for first pass
        self.ctx.disable(moderngl.BLEND)
        # Set color mask to only write to red channel
        self.ctx.color_mask = (True, False, False, True)  # R, G, B, A
        self.render_eye(left_eye, (1.0, 0.0, 0.0), time)  # Red mask

        # Clear depth buffer but keep color buffer
        self.ctx.clear(depth=1.0)

        # RENDER RIGHT EYE (GREEN AND BLUE CHANNELS)
        # Enable additive blending for second pass
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        # Set color mask to only write to green and blue channels
        self.ctx.color_mask = (False, True, True, True)  # R, G, B, A
        self.render_eye(right_eye, (0.0, 1.0, 1.0), time)  # Cyan mask

        # Restore settings for next frame
        self.ctx.disable(moderngl.BLEND)
        self.ctx.color_mask = (True, True, True, True)

    def on_key_event(self, key, action, modifiers):
        """Handle keyboard input for adjusting eye separation"""
        if action == self.wnd.keys.ACTION_PRESS:
            if key == self.wnd.keys.EQUAL or key == self.wnd.keys.LEFT:  # + key
                self.eye_separation += 0.1
                print(f"Eye separation: {self.eye_separation:.1f}")
            elif key == self.wnd.keys.MINUS or key == self.wnd.keys.RIGHT:  # - key
                self.eye_separation = max(0.1, self.eye_separation - 0.1)
                print(f"Eye separation: {self.eye_separation:.1f}")


if __name__ == '__main__':
    mglw.run_window_config(SpecularStreakScene)