import moderngl
import moderngl_window as mglw
from pyrr import Matrix44, Vector3
import numpy as np
import math
from PIL import Image
import os
from datetime import datetime

#
# THE CORRECT WAY TO DOWNLOAD THE PICTURES FOR BOTH EYES IS BY PRESSING T WHEN EVERYTHING HAS BEEN GENERATED
#

class SpecularStreakScene(mglw.WindowConfig):
    gl_version = (3, 3)
    title = "Anaglyph 3D Specular Streak Demo - Screenshot Mode"
    window_size = (2240, 1400)
    resource_dir = '.'

    #crop_size = (740, 920)  # width x height in center region
    crop_size = (370, 920) #For smaller pictures (CORRECT CROP_SIZE SO THAT ITS NOT COMPRESSED)


    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.camera_pos = np.array([0.0, 1.7, 0.0], dtype='f4')

        # Stereo Hyper parameters
        self.eye_separation = 0.065  # 0.065  # iipd
        self.theta = math.radians(4)  # rotation angle around z-axis

        # theta that are dones
        # 0, 2.3
        self.good_light_pos = (0, 2, -50.0)
        self.fovy=60
        self.light_circle_radius=0.25
        self.roughness_strength = 0 #This is just the amplitude for the ground
        self.k = 1 #THIS IS K*5(in the ground generation) but nomenclature wise its already too late since i already had generated my images and I would need to change the names as well to add k and amplitude
        #The names of the generated images are:
        #theta_{integerPartTheta_floatPartTheta}_roughness_{integerPartk}_{floatPartAmpltiude(roughness_strength)}_left_eye.png

        # plane config
        self.plane_size = 50
        grid_width = 1000  # x-axis
        grid_height = 1000  # z-xais

        # gen plane
        vertices, normals, indices = self.generate_plane_grid(
            self.plane_size, grid_width, grid_height
        )

        vbo = self.ctx.buffer(vertices.tobytes())
        nbo = self.ctx.buffer(normals.tobytes())
        ibo = self.ctx.buffer(indices.tobytes())

        self.program = self.load_program(
            vertex_shader='plane.vert',
            fragment_shader='rough_plane.frag'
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

        # need blending
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA


        print(f"Generated plane with {len(vertices) // 3} vertices and {len(indices) // 3} triangles")
        print("Screenshot mode enabled")
        print("Controls:")
        print("  +/- or Left/Right arrows: Adjust eye separation")
        print("  Up/Down arrows: Rotate up vectors of eyes")
        print("  R: Reset rotation to 0")
        print("  S: Save screenshot to Images folder")
        print("  T: Take left and right eye screenshots")

    def setup_static_plane_shader(self):
        vertex_shader = """
        #version 330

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

            mat3 normal_matrix = mat3(transpose(inverse(u_model)));
            frag_normal = normalize(normal_matrix * in_normal);

            gl_Position = u_proj * u_view * world_pos;
        }
        """

        fragment_shader = """
        #version 330

        in vec3 frag_pos;
        in vec3 frag_normal;
        out vec4 frag_color;

        uniform vec3 u_light_pos;

        void main() {
            vec3 normal = normalize(frag_normal);
            vec3 light_dir = normalize(u_light_pos - frag_pos);

            float diff = max(dot(normal, light_dir), 0.0);

            vec3 ambient = vec3(0.06, 0.06, 0.06);
            vec3 diffuse = vec3(0.4, 0.4, 0.4) * diff;  // Same as rough_plane.frag

            vec3 result = ambient + diffuse;

            frag_color = vec4(result, 1.0);
        }
        """

        self.static_plane_program = self.ctx.program(
            vertex_shader=vertex_shader,
            fragment_shader=fragment_shader
        )

    def setup_grid_lines(self):
        # lines
        grid_vertices, grid_indices = self.generate_diagonal_grid_lines()

        # buffers
        grid_vbo = self.ctx.buffer(grid_vertices.tobytes())
        grid_ibo = self.ctx.buffer(grid_indices.tobytes())

        self.grid_program = self.create_grid_shader()

        # VAO
        self.grid_vao = self.ctx.vertex_array(
            self.grid_program,
            [(grid_vbo, '3f', 'in_position')],
            index_buffer=grid_ibo
        )

    def generate_diagonal_grid_lines(self):
        vertices = []
        indices = []

        plane_size = self.plane_size
        line_spacing = 10   # distance between diagonal lines

        for offset in range(-2 * plane_size, 2 * plane_size + 1, line_spacing):
            start_x = max(-plane_size, -plane_size - offset)
            end_x = min(plane_size, plane_size - offset)

            if start_x <= end_x:
                start_z = start_x + offset
                end_z = end_x + offset

                # clamp z
                if start_z < -plane_size:
                    start_z = -plane_size
                    start_x = start_z - offset
                if end_z > plane_size:
                    end_z = plane_size
                    end_x = end_z - offset

                if start_x <= end_x and start_z >= -plane_size and start_z <= plane_size and end_z >= -plane_size and end_z <= plane_size:
                    vertices.extend([start_x, 0, start_z])
                    vertices.extend([end_x, 0, end_z])

        for offset in range(-2 * plane_size, 2 * plane_size + 1, line_spacing):
            start_x = max(-plane_size, offset - plane_size)
            end_x = min(plane_size, offset + plane_size)

            if start_x <= end_x:
                start_z = -start_x + offset
                end_z = -end_x + offset

                # clamp z
                if start_z > plane_size:
                    start_z = plane_size
                    start_x = -(start_z - offset)
                if end_z < -plane_size:
                    end_z = -plane_size
                    end_x = -(end_z - offset)

                if start_x <= end_x and start_z >= -plane_size and start_z <= plane_size and end_z >= -plane_size and end_z <= plane_size:
                    vertices.extend([start_x, 0, start_z])
                    vertices.extend([end_x, 0, end_z])

        vertex_count = len(vertices) // 3
        for i in range(0, vertex_count, 2):
            indices.extend([i, i + 1])

        return np.array(vertices, dtype='f4'), np.array(indices, dtype='i4')

    def create_grid_shader(self):
        # GRID LINES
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
            vec3 line_color = vec3(0.5, 0.5, 0.5);
            vec3 masked_color = line_color * u_color_mask;
            frag_color = vec4(masked_color, 1.0);
        }
        """

        return self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)

    def render_grid_lines(self, eye_pos, color_mask):
        # no theta
        static_camera_pos = Vector3(eye_pos)

        bottom_target = Vector3([0.0, 0.0, -15.0])
        top_target = Vector3([0.0, 0.0, -85.0])

        theta_factor = self.theta / (math.pi / 4)
        theta_factor = max(-1.0, min(1.0, theta_factor))

        target_pos = bottom_target + (top_target - bottom_target) * (theta_factor + 1.0) / 2.0

        # No rotation
        base_up = Vector3([0.0, 1.0, 0.0])
        forward = (target_pos - static_camera_pos).normalised

        rotation_angle = 0.0

        cos_theta = math.cos(rotation_angle)
        sin_theta = math.sin(rotation_angle)

        up_rotated = (base_up * cos_theta +
                      forward.cross(base_up) * sin_theta +
                      forward * (forward.dot(base_up)) * (1 - cos_theta))

        # matrices
        projection = Matrix44.perspective_projection(self.fovy, self.wnd.aspect_ratio, 0.1, 1000.0)
        view = Matrix44.look_at(
            eye=static_camera_pos,
            target=target_pos,
            up=up_rotated
        )
        angle = math.radians(0)
        model = Matrix44.from_y_rotation(angle)

        # uniforms
        self.grid_program['u_proj'].write(projection.astype('f4').tobytes())
        self.grid_program['u_view'].write(view.astype('f4').tobytes())
        self.grid_program['u_model'].write(model.astype('f4').tobytes())
        self.grid_program['u_color_mask'].value = color_mask

        # Render
        self.grid_vao.render(mode=moderngl.LINES)

    def setup_light_circle(self):
        # gen geo
        circle_vertices, circle_indices = self.generate_circle(radius=self.light_circle_radius, segments=32)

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
        # LIGHT SHADER FOR MY CIRCLE (WITH ANAGLYPH SUPPORT)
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

    def save_screenshot_with_name(self, filename, crop_center=None):
        try:
            # img directory
            if not os.path.exists('Images'):
                os.makedirs('Images')

            # pixels from framebuffer
            width, height = self.wnd.size
            pixels = self.ctx.screen.read(components=3)

            # PIL
            img = Image.frombytes('RGB', (width, height), pixels)

            # flip img vertically since origin is bottom left instead of top left
            img = img.transpose(Image.FLIP_TOP_BOTTOM)

            # crop to center if requested (when pressing T)
            if crop_center:
                crop_width, crop_height = crop_center
                center_x = width // 2
                center_y = height // 2

                left = center_x - crop_width // 2
                top = center_y - crop_height // 2
                right = center_x + crop_width // 2
                bottom = center_y + crop_height // 2

                # bounds check
                left = max(0, left)
                top = max(0, top)
                right = min(width, right)
                bottom = min(height, bottom)

                img = img.crop((left, top, right, bottom))
                print(f"cropped to center region: {crop_width}x{crop_height}")

            # save image
            full_path = f"Images/{filename}"
            img.save(full_path)
            print(f"Screenshot saved as: {full_path}")

        except Exception as e:
            print(f"Error saving screenshot: {e}")

    def take_eye_screenshots(self):
        # get time
        current_time = 0.0

        # basefilename
        theta_degrees = f"{math.degrees(self.theta):.1f}".replace('.', '_')
        roughness_int = f"{int(self.roughness_strength * 1000):03d}"

        print(
            f"taking center-cropped screenshots with theta={math.degrees(self.theta):.1f}° and roughness={self.roughness_strength:.3f}")

        # left eye white, right eye black
        self.render_single_eye_view(current_time, left_eye_white=True)
        filename1 = f"theta_{theta_degrees}_roughness_{self.k}_{roughness_int}_left_eye.png"
        self.save_screenshot_with_name(filename1, crop_center=self.crop_size)

        # right eye white, left eye black
        self.render_single_eye_view(current_time, left_eye_white=False)
        filename2 = f"theta_{theta_degrees}_roughness_{self.k}_{roughness_int}_right_eye.png"
        self.save_screenshot_with_name(filename2, crop_center=self.crop_size)

    def render_single_eye_view(self, time, left_eye_white=True):
        self.ctx.clear(0.0, 0.0, 0.0)

        # static plane first
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.color_mask = (True, True, True, True)  # Full color

        self.render_static_plane()

        # FIRST PASS: Grid lines
        self.ctx.enable(moderngl.BLEND)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE

        left_eye, right_eye = self.get_eye_positions()

        if left_eye_white:
            # Left eye white, right eye black
            self.ctx.color_mask = (True, True, True, True)
            self.render_grid_lines(left_eye, (1.0, 1.0, 1.0))  # White
            self.render_grid_lines(right_eye, (0.0, 0.0, 0.0))  # Black
        else:
            # Right eye white, left eye black
            self.ctx.color_mask = (True, True, True, True)
            self.render_grid_lines(left_eye, (0.0, 0.0, 0.0))  # Black
            self.render_grid_lines(right_eye, (1.0, 1.0, 1.0))  # White

        # SECOND PASS: Streak effect with plane/light source
        self.ctx.enable(moderngl.BLEND)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE

        if left_eye_white:
            # Left eye white, right eye black
            self.ctx.color_mask = (True, True, True, True)
            self.render_eye(left_eye, (1.0, 1.0, 1.0), time, is_left_eye=True)  # White
            self.render_eye(right_eye, (0.0, 0.0, 0.0), time, is_left_eye=False)  # Black
        else:
            # Right eye white, left eye black
            self.ctx.color_mask = (True, True, True, True)
            self.render_eye(left_eye, (0.0, 0.0, 0.0), time, is_left_eye=True)  # Black
            self.render_eye(right_eye, (1.0, 1.0, 1.0), time, is_left_eye=False)  # White

        self.ctx.color_mask = (True, True, True, True)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

    def generate_plane_grid(self, size, width_segments, height_segments):
        vertices = []
        indices = []

        # gen vertex
        for i in range(height_segments + 1):
            for j in range(width_segments + 1):
                # get base pos
                x = (j / width_segments) * 2 * size / 2 - size / 2
                z = (i / height_segments) * 2 * size - size

                # height variation
                amplitude = self.roughness_strength
                y = amplitude * np.cos(2 * math.pi * self.k / 10.0 * x) * np.cos(2 * math.pi * self.k / 5.0 * z)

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
        projection = Matrix44.perspective_projection(self.fovy, self.wnd.aspect_ratio, 0.1, 1000.0)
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
        self.static_plane_program['u_light_pos'].value = self.good_light_pos  # Same light position as rough plane

        # render plane
        self.static_plane_vao.render()

    def get_eye_positions(self):
        # normal vectors
        forward = Vector3([0.0, 0.0, -15.0]) - Vector3(self.camera_pos)
        forward = forward.normalised
        up = Vector3([0.0, 1.0, 0.0])
        right = up.cross(forward).normalised

        # eye pos
        left_eye = self.camera_pos  + right * (self.eye_separation / 2)
        right_eye = self.camera_pos  - right * (self.eye_separation / 2)

        return left_eye, right_eye

    def render_eye(self, eye_pos, color_mask, time, is_left_eye=True):
        light_pos = self.good_light_pos  # fixed point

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
        projection = Matrix44.perspective_projection(self.fovy, self.wnd.aspect_ratio, 0.1, 1000.0)
        view = Matrix44.look_at(
            eye=Vector3(eye_pos),
            target=target_pos,  # from pos
            up=up_rotated
        )

        # render plane with specular effect
        model = Matrix44.identity()
        self.program['u_proj'].write(projection.astype('f4').tobytes())
        self.program['u_view'].write(view.astype('f4').tobytes())
        self.program['u_model'].write(model.astype('f4').tobytes())
        self.program['u_camera_pos'].value = tuple(eye_pos)
        self.program['u_light_pos'].value = light_pos
        self.program['u_specular_power'].value = 1000.0
        self.program['u_color_mask'].value = color_mask

        self.vao.render()

        #Fixed light circle
        light_circle_pos = self.good_light_pos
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
        """self.ctx.color_mask = (True, False, False, True)
        self.render_grid_lines(left_eye, (1.0, 0.0, 0.0))

        # RIGHT EYE grid lines in CYAN
        self.ctx.color_mask = (False, True, True, True)
        self.render_grid_lines(right_eye, (0.0, 1.0, 1.0))"""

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
            elif key == self.wnd.keys.S:  # S key - save screenshot
                self.save_screenshot()
            elif key == self.wnd.keys.T:  # T key - take eye screenshots
                self.take_eye_screenshots()


if __name__ == '__main__':
    mglw.run_window_config(SpecularStreakScene)