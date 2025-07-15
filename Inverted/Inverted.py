import moderngl
import moderngl_window as mglw
from pyrr import Matrix44, Vector3
import numpy as np
import math


class SpecularStreakScene(mglw.WindowConfig):
    gl_version = (3, 3)
    title = "Specular Streak Demo"
    window_size = (1280, 720)
    resource_dir = '.'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.camera_pos = np.array([0.0, 5.0, 0.0], dtype='f4')

        # plane config
        plane_size = 200
        grid_width = 100  # x-axis
        grid_height = 100  # z-xais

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

        # Create light circle representation
        self.setup_light_circle()

        self.ctx.disable(moderngl.CULL_FACE)

        print(f"Generated plane with {len(vertices) // 3} vertices and {len(indices) // 3} triangles")

    def setup_light_circle(self):
        # Generate circle geometry
        circle_vertices, circle_indices = self.generate_circle(radius=1.0, segments=32)

        # Create buffers for the circle
        circle_vbo = self.ctx.buffer(circle_vertices.tobytes())
        circle_ibo = self.ctx.buffer(circle_indices.tobytes())

        # Create simple shader program for the light circle
        self.light_program = self.create_light_shader()

        # Create VAO for the circle
        self.light_vao = self.ctx.vertex_array(
            self.light_program,
            [(circle_vbo, '3f', 'in_position')],
            index_buffer=circle_ibo
        )

    def generate_circle(self, radius=1.0, segments=32):
        vertices = [0.0, 0.0, 0.0]  # Center vertex
        indices = []

        # Generate vertices around the circle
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
        #LIGHT SHADER FOR MY CIRCLE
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

        void main() {
            frag_color = vec4(u_light_color-1.0, 1.0);
        }
        """

        return self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)

    def generate_plane_grid(self, size, width_segments, height_segments):
        vertices = []
        normals = []
        indices = []

        # gen everytice
        for i in range(height_segments + 1):
            for j in range(width_segments + 1):
                # get position
                x = (j / width_segments) * 2 * size - size
                z = (i / height_segments) * 2 * size - size
                y = 0.0

                vertices.extend([x, y, z])

                variation_strength = 0
                # Create a base upward normal with random tilt
                nx = np.random.uniform(-variation_strength, variation_strength)
                nz = np.random.uniform(-variation_strength / 10, variation_strength / 10)
                ny = 1.0
                # Normalize to unit length
                normal_length = math.sqrt(nx * nx + ny * ny + nz * nz)
                normals.extend([nx / normal_length, ny / normal_length, nz / normal_length])

                # all normal point up
                # normals.extend([0.0, 1.0, 0.0])

        # triangles
        for i in range(height_segments):
            for j in range(width_segments):
                # vertex for current quad
                top_left = i * (width_segments + 1) + j
                top_right = top_left + 1
                bottom_left = (i + 1) * (width_segments + 1) + j
                bottom_right = bottom_left + 1

                indices.extend([top_left, bottom_left, top_right])
                indices.extend([top_right, bottom_left, bottom_right])

        return (
            np.array(vertices, dtype='f4'),
            np.array(normals, dtype='f4'),
            np.array(indices, dtype='i4')
        )

    def on_render(self, time: float, frame_time: float):
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.clear(0.2, 0.2, 0.2)

        # Calculate light position
        light_y_offset = 20.0 * math.sin(time * 0.5)
        light_pos = (0.0, 30.0 + light_y_offset, -100.0)

        # Setup matrices
        #fovy was 45 degrees
        projection = Matrix44.perspective_projection(60.0, self.wnd.aspect_ratio, 0.1, 1000.0)
        view = Matrix44.look_at(
            eye=Vector3(self.camera_pos),
            target=Vector3([0.0, 0.0, -15.0]),
            up=Vector3([0.0, 1.0, 0.0])
        )

        # Render the plane
        model = Matrix44.identity()
        self.program['u_proj'].write(projection.astype('f4').tobytes())
        self.program['u_view'].write(view.astype('f4').tobytes())
        self.program['u_model'].write(model.astype('f4').tobytes())
        self.program['u_camera_pos'].value = tuple(self.camera_pos)
        self.program['u_light_pos'].value = light_pos
        self.program['u_specular_power'].value = 400.0

        self.vao.render()

        # Render the light circle (closer to camera, same Y movement)
        light_circle_pos = (0.0, 15.0 + light_y_offset * 0.5, -100.0)  # Closer and reduced Y movement
        light_model = Matrix44.from_translation(light_circle_pos)

        self.light_program['u_proj'].write(projection.astype('f4').tobytes())
        self.light_program['u_view'].write(view.astype('f4').tobytes())
        self.light_program['u_model'].write(light_model.astype('f4').tobytes())
        self.light_program['u_light_color'].value = (1.0, 1.0, 1.0)  #white

        self.light_vao.render()


if __name__ == '__main__':
    mglw.run_window_config(SpecularStreakScene)