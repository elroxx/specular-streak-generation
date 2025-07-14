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

        # Plane configuration - easily adjustable
        plane_size = 200
        grid_width = 50  # x-axis
        grid_height = 50  # z-xais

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

        self.ctx.disable(moderngl.CULL_FACE)

        print(f"Generated plane with {len(vertices) // 3} vertices and {len(indices) // 3} triangles")

    def generate_plane_grid(self, size, width_segments, height_segments):
        vertices = []
        normals = []
        indices = []

        # gen everrtice
        for i in range(height_segments + 1):
            for j in range(width_segments + 1):
                # get position
                x = (j / width_segments) * 2 * size - size
                z = (i / height_segments) * 2 * size - size
                y = 0.0

                vertices.extend([x, y, z])

                #all normal point up
                normals.extend([0.0, 1.0, 0.0])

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
        self.ctx.clear(0.1, 0.1, 0.1)

        model = Matrix44.identity()

        projection = Matrix44.perspective_projection(45.0, self.wnd.aspect_ratio, 0.1, 1000.0)
        view = Matrix44.look_at(
            eye=Vector3(self.camera_pos),
            target=Vector3([0.0, 0.0, -15.0]),
            up=Vector3([0.0, 1.0, 0.0])
        )

        self.program['u_proj'].write(projection.astype('f4').tobytes())
        self.program['u_view'].write(view.astype('f4').tobytes())
        self.program['u_model'].write(model.astype('f4').tobytes())
        self.program['u_camera_pos'].value = tuple(self.camera_pos)

        # light up and down
        light_y_offset = 20.0 * math.sin(time * 0.5)
        self.program['u_light_pos'].value = (0.0, 30.0 + light_y_offset, -100.0)

        self.program['u_specular_power'].value = 400.0

        self.vao.render()


if __name__ == '__main__':
    mglw.run_window_config(SpecularStreakScene)