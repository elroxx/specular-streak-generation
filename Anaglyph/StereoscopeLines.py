import pygame
import moderngl
from pyrr import Matrix44, Vector3
import numpy as np
import math
import sys
import os


class StereoscopicEyeWindow:
    def __init__(self, eye_type='left'):
        self.eye_type = eye_type
        self.running = True

        # Initialize pygame
        pygame.init()

        # Set window position
        if eye_type == 'left':
            os.environ['SDL_VIDEO_WINDOW_POS'] = '100,100'
        else:
            os.environ['SDL_VIDEO_WINDOW_POS'] = '800,100'

        # Create window
        self.screen = pygame.display.set_mode((640, 720), pygame.OPENGL | pygame.DOUBLEBUF)
        pygame.display.set_caption(f'{eye_type.capitalize()} Eye - Stereoscopic View')

        # Create OpenGL context
        self.ctx = moderngl.create_context()

        # Scene parameters
        self.camera_pos = np.array([0.0, 1.8, 0.0], dtype='f4')
        self.eye_separation = 0.065
        self.theta = math.radians(2.3)

        # Setup scene
        self.setup_scene()

        # Configure OpenGL
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        print(f"{eye_type.capitalize()} eye window initialized")

    def setup_scene(self):
        # Generate plane geometry
        plane_size = 100
        grid_width = 500
        grid_height = 500

        vertices, normals, indices = self.generate_plane_grid(
            plane_size, grid_width, grid_height
        )

        # Create buffers
        vbo = self.ctx.buffer(vertices.tobytes())
        nbo = self.ctx.buffer(normals.tobytes())
        ibo = self.ctx.buffer(indices.tobytes())

        # Main specular shader
        self.program = self.create_specular_program()
        self.vao = self.ctx.vertex_array(
            self.program,
            [(vbo, '3f', 'in_position'), (nbo, '3f', 'in_normal')],
            index_buffer=ibo
        )

        # Static plane shader
        self.static_program = self.create_static_program()
        self.static_vao = self.ctx.vertex_array(
            self.static_program,
            [(vbo, '3f', 'in_position'), (nbo, '3f', 'in_normal')],
            index_buffer=ibo
        )

        # Grid lines
        self.setup_grid_lines()

        # Light circle
        self.setup_light_circle()

    def create_specular_program(self):
        vertex_shader = """
        #version 330 core

        in vec3 in_position;
        in vec3 in_normal;

        uniform mat4 u_proj;
        uniform mat4 u_view;
        uniform mat4 u_model;

        out vec3 frag_pos;
        out vec3 frag_normal;

        void main() {
            vec4 world_pos = u_model * vec4(in_position, 1.0);
            frag_pos = world_pos.xyz;
            frag_normal = normalize((u_model * vec4(in_normal, 0.0)).xyz);
            gl_Position = u_proj * u_view * world_pos;
        }
        """

        fragment_shader = """
        #version 330 core

        in vec3 frag_pos;
        in vec3 frag_normal;

        uniform vec3 u_camera_pos;
        uniform vec3 u_light_pos;
        uniform float u_specular_power;

        out vec4 frag_color;

        void main() {
            vec3 light_dir = normalize(u_light_pos - frag_pos);
            vec3 view_dir = normalize(u_camera_pos - frag_pos);
            vec3 reflect_dir = reflect(-light_dir, frag_normal);

            float spec = pow(max(dot(view_dir, reflect_dir), 0.0), u_specular_power);
            vec3 specular = vec3(spec);

            vec3 base_color = vec3(0.05, 0.05, 0.1);
            vec3 final_color = base_color + specular;

            frag_color = vec4(final_color, 1.0);
        }
        """

        return self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)

    def create_static_program(self):
        vertex_shader = """
        #version 330 core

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
        #version 330 core

        in vec3 frag_normal;
        out vec4 frag_color;

        void main() {
            vec3 light_dir = normalize(vec3(0.0, 1.0, 0.5));
            float ndotl = max(0.2, dot(frag_normal, light_dir));
            vec3 gray_color = vec3(0.1, 0.1, 0.1) * ndotl;
            frag_color = vec4(gray_color, 1.0);
        }
        """

        return self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)

    def setup_grid_lines(self):
        grid_vertices, grid_indices = self.generate_grid_lines()
        grid_vbo = self.ctx.buffer(grid_vertices.tobytes())
        grid_ibo = self.ctx.buffer(grid_indices.tobytes())

        vertex_shader = """
        #version 330 core
        in vec3 in_position;
        uniform mat4 u_proj;
        uniform mat4 u_view;
        uniform mat4 u_model;
        void main() {
            gl_Position = u_proj * u_view * u_model * vec4(in_position, 1.0);
        }
        """

        fragment_shader = """
        #version 330 core
        out vec4 frag_color;
        void main() {
            frag_color = vec4(0.5, 0.5, 0.5, 1.0);
        }
        """

        self.grid_program = self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)
        self.grid_vao = self.ctx.vertex_array(
            self.grid_program,
            [(grid_vbo, '3f', 'in_position')],
            index_buffer=grid_ibo
        )

    def setup_light_circle(self):
        circle_vertices, circle_indices = self.generate_circle(radius=1.0, segments=32)
        circle_vbo = self.ctx.buffer(circle_vertices.tobytes())
        circle_ibo = self.ctx.buffer(circle_indices.tobytes())

        vertex_shader = """
        #version 330 core
        in vec3 in_position;
        uniform mat4 u_proj;
        uniform mat4 u_view;
        uniform mat4 u_model;
        void main() {
            gl_Position = u_proj * u_view * u_model * vec4(in_position, 1.0);
        }
        """

        fragment_shader = """
        #version 330 core
        out vec4 frag_color;
        uniform vec3 u_light_color;
        void main() {
            frag_color = vec4(u_light_color, 1.0);
        }
        """

        self.light_program = self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)
        self.light_vao = self.ctx.vertex_array(
            self.light_program,
            [(circle_vbo, '3f', 'in_position')],
            index_buffer=circle_ibo
        )

    def generate_plane_grid(self, size, width_segments, height_segments):
        vertices = []
        indices = []
        roughness_strength = 0

        for i in range(height_segments + 1):
            for j in range(width_segments + 1):
                x = (j / width_segments) * 2 * size - size
                z = (i / height_segments) * 2 * size - size
                y = np.random.uniform(-roughness_strength, roughness_strength)
                vertices.extend([x, y, z])

        for i in range(height_segments):
            for j in range(width_segments):
                top_left = i * (width_segments + 1) + j
                top_right = top_left + 1
                bottom_left = (i + 1) * (width_segments + 1) + j
                bottom_right = bottom_left + 1

                indices.extend([top_left, bottom_left, top_right])
                indices.extend([top_right, bottom_left, bottom_right])

        vertices_array = np.array(vertices, dtype='f4').reshape(-1, 3)
        indices_array = np.array(indices, dtype='i4')
        normals = self.calculate_normals(vertices_array, indices_array)

        return vertices_array.flatten(), normals.flatten(), indices_array

    def calculate_normals(self, vertices, indices):
        num_vertices = len(vertices)
        normals = np.zeros((num_vertices, 3), dtype='f4')

        for i in range(0, len(indices), 3):
            v0_idx, v1_idx, v2_idx = indices[i], indices[i + 1], indices[i + 2]
            v0, v1, v2 = vertices[v0_idx], vertices[v1_idx], vertices[v2_idx]

            edge1 = v1 - v0
            edge2 = v2 - v0
            face_normal = np.cross(edge1, edge2)

            length = np.linalg.norm(face_normal)
            if length > 0:
                face_normal = face_normal / length

            normals[v0_idx] += face_normal
            normals[v1_idx] += face_normal
            normals[v2_idx] += face_normal

        for i in range(num_vertices):
            length = np.linalg.norm(normals[i])
            if length > 0:
                normals[i] = normals[i] / length
            else:
                normals[i] = [0.0, 1.0, 0.0]

        return normals

    def generate_grid_lines(self):
        vertices = []
        indices = []
        plane_size = 100
        line_spacing = 10

        for z in range(-plane_size, plane_size + 1, line_spacing):
            vertices.extend([-plane_size, 0.01, z])
            vertices.extend([plane_size, 0.01, z])

        for x in range(-plane_size, plane_size + 1, line_spacing):
            vertices.extend([x, 0.01, -plane_size])
            vertices.extend([x, 0.01, plane_size])

        vertex_count = len(vertices) // 3
        for i in range(0, vertex_count, 2):
            indices.extend([i, i + 1])

        return np.array(vertices, dtype='f4'), np.array(indices, dtype='i4')

    def generate_circle(self, radius=1.0, segments=32):
        vertices = [0.0, 0.0, 0.0]
        indices = []

        for i in range(segments):
            angle = 2.0 * math.pi * i / segments
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            vertices.extend([x, y, 0.0])

        for i in range(segments):
            next_i = (i + 1) % segments
            indices.extend([0, i + 1, next_i + 1])

        return np.array(vertices, dtype='f4'), np.array(indices, dtype='i4')

    def get_eye_position(self):
        forward = Vector3([0.0, 0.0, -15.0]) - Vector3(self.camera_pos)
        forward = forward.normalised
        up = Vector3([0.0, 1.0, 0.0])
        right = up.cross(forward).normalised

        if self.eye_type == 'left':
            return self.camera_pos + right * (self.eye_separation / 2)
        else:
            return self.camera_pos - right * (self.eye_separation / 2)

    def render_frame(self):
        self.ctx.clear(0.0, 0.0, 0.0)
        self.ctx.viewport = (0, 0, 640, 720)

        eye_pos = self.get_eye_position()
        light_pos = (0.0, 1.0, -10.0)
        is_left_eye = (self.eye_type == 'left')

        # Calculate view matrices
        bottom_target = Vector3([0.0, 0.0, -15.0])
        top_target = Vector3([0.0, 0.0, -85.0])

        theta_factor = self.theta / (math.pi / 4)
        theta_factor = max(-1.0, min(1.0, theta_factor))

        target_pos = bottom_target + (top_target - bottom_target) * (theta_factor + 1.0) / 2.0

        base_up = Vector3([0.0, 1.0, 0.0])
        forward = (target_pos - Vector3(eye_pos)).normalised

        rotation_angle = -self.theta if is_left_eye else self.theta

        cos_theta = math.cos(rotation_angle)
        sin_theta = math.sin(rotation_angle)

        up_rotated = (base_up * cos_theta +
                      forward.cross(base_up) * sin_theta +
                      forward * (forward.dot(base_up)) * (1 - cos_theta))

        projection = Matrix44.perspective_projection(60.0, 640 / 720, 0.1, 1000.0)
        view = Matrix44.look_at(
            eye=Vector3(eye_pos),
            target=target_pos,
            up=up_rotated
        )

        # Render static plane
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        model = Matrix44.identity()
        self.static_program['u_proj'].write(projection.astype('f4').tobytes())
        self.static_program['u_view'].write(view.astype('f4').tobytes())
        self.static_program['u_model'].write(model.astype('f4').tobytes())
        self.static_vao.render()

        # Render grid lines
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE

        self.grid_program['u_proj'].write(projection.astype('f4').tobytes())
        self.grid_program['u_view'].write(view.astype('f4').tobytes())
        self.grid_program['u_model'].write(model.astype('f4').tobytes())
        self.grid_vao.render(mode=moderngl.LINES)

        # Render specular plane
        self.program['u_proj'].write(projection.astype('f4').tobytes())
        self.program['u_view'].write(view.astype('f4').tobytes())
        self.program['u_model'].write(model.astype('f4').tobytes())
        self.program['u_camera_pos'].value = tuple(eye_pos)
        self.program['u_light_pos'].value = light_pos
        self.program['u_specular_power'].value = 400.0
        self.vao.render()

        # Render light circle
        light_circle_pos = (0.0, 10.0, -100.0)
        light_model = Matrix44.from_translation(light_circle_pos)

        self.light_program['u_proj'].write(projection.astype('f4').tobytes())
        self.light_program['u_view'].write(view.astype('f4').tobytes())
        self.light_program['u_model'].write(light_model.astype('f4').tobytes())
        self.light_program['u_light_color'].value = (1.0, 1.0, 1.0)
        self.light_vao.render()

        pygame.display.flip()

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False

    def run(self):
        clock = pygame.time.Clock()

        while self.running:
            self.handle_events()
            self.render_frame()
            clock.tick(60)  # 60 FPS

        pygame.quit()


if __name__ == '__main__':
    print("Stereoscopic Dual Window Demo")
    print("Usage:")
    print("  python script.py left   - for left eye window")
    print("  python script.py right  - for right eye window")
    print("  python script.py        - for left eye (default)")
    print("\nControls:")
    print("  ESC - Exit")
    print("\nRun this script twice with 'left' and 'right' arguments for stereoscopic viewing")

    # Determine which eye to show
    eye_type = 'left'
    if len(sys.argv) > 1:
        if sys.argv[1].lower() in ['right', 'r']:
            eye_type = 'right'

    window = StereoscopicEyeWindow(eye_type)
    window.run()