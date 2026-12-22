"""
Управление:
  W / S         — тетраэдр: сдвиг по Y
  A / D         — тетраэдр: сдвиг по X
  Q / E         — тетраэдр: сдвиг по Z
  ↑ / ↓         — куб №1: доля цвета (0 = текстура, 1 = цвет вершин)
  ← / →         — куб №2: смешение двух текстур (0 = tex1, 1 = tex2)
  1 / 2         — круг: масштаб по X (увеличить / уменьшить)
  3 / 4         — круг: масштаб по Y (увеличить / уменьшить)
  ESC           — выход
"""

import sys
import ctypes
import numpy as np
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader

# Матричные примитивы

def perspective(fovy, aspect, near, far):
    """Перспективная проекция"""
    f = 1.0 / np.tan(fovy / 2.0)
    M = np.zeros((4, 4), dtype=np.float32)
    M[0, 0] = f / aspect
    M[1, 1] = f
    M[2, 2] = (far + near) / (near - far)
    M[2, 3] = 2.0 * far * near / (near - far)
    M[3, 2] = -1.0
    return M


def lookAt(eye, center, up):
    """Матрица вида"""
    eye = np.array(eye, np.float32)
    center = np.array(center, np.float32)
    up = np.array(up, np.float32)
    f = center - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4, dtype=np.float32)
    M[0, :3] = s; M[0, 3] = -np.dot(s, eye)
    M[1, :3] = u; M[1, 3] = -np.dot(u, eye)
    M[2, :3] = -f; M[2, 3] = np.dot(f, eye)
    return M


def rotX(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [1, 0,  0, 0],
        [0, c, -s, 0],
        [0, s,  c, 0],
        [0, 0,  0, 1]
    ], dtype=np.float32)


def rotY(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([
        [ c, 0, s, 0],
        [ 0, 1, 0, 0],
        [-s, 0, c, 0],
        [ 0, 0, 0, 1]
    ], dtype=np.float32)

#  Генерация геометрии

def make_tetrahedron():
    """
    Правильный тетраэдр, вписанный в сферу радиуса 1.
    Вершины предварительно повёрнуты — чтобы было видно,
    что это тетраэдр (а не «плоский» треугольник).
    """
    s = 1.0 / np.sqrt(3.0)
    R = rotX(0.4)[:3, :3] @ rotY(0.6)[:3, :3]
    base = np.array([
        [ 1,  1,  1],
        [ 1, -1, -1],
        [-1,  1, -1],
        [-1, -1,  1],
    ], dtype=np.float32) * s
    v = base @ R.T                       # поворот вершин

    # цвета в вершинах (градиент)
    colors = [
        (1.0, 0.2, 0.2),
        (0.2, 1.0, 0.2),
        (0.2, 0.4, 1.0),
        (1.0, 1.0, 0.2),
    ]

    # 4 грани × 3 вершины = 12 вершин (без индексации)
    faces = [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)]
    pos, col = [], []
    for face in faces:
        for i in face:
            pos.extend(v[i])
            col.extend(colors[i])

    return np.array(pos, np.float32), np.array(col, np.float32)


def make_cube():
    """
    Куб с гранью 2 (от -1 до 1).
    24 вершины (по 4 на грань), 36 индексов.
    Для каждой грани — своя вершина, свой цвет и свои UV.
    """
    faces = [
        # +X
        (( 1, -1, -1), ( 1,  1, -1), ( 1,  1,  1), ( 1, -1,  1)),
        # -X
        ((-1, -1, -1), (-1, -1,  1), (-1,  1,  1), (-1,  1, -1)),
        # +Y
        ((-1,  1, -1), (-1,  1,  1), ( 1,  1,  1), ( 1,  1, -1)),
        # -Y
        ((-1, -1, -1), ( 1, -1, -1), ( 1, -1,  1), (-1, -1,  1)),
        # +Z
        ((-1, -1,  1), ( 1, -1,  1), ( 1,  1,  1), (-1,  1,  1)),
        # -Z
        ((-1, -1, -1), (-1,  1, -1), ( 1,  1, -1), ( 1, -1, -1)),
    ]
    uvs = [(0, 0), (1, 0), (1, 1), (0, 1)]
    fcolors = [
        (1.0, 0.3, 0.3), (0.3, 1.0, 0.3), (0.3, 0.3, 1.0),
        (1.0, 1.0, 0.3), (1.0, 0.3, 1.0), (0.3, 1.0, 1.0),
    ]

    pos, col, uv, idx = [], [], [], []
    for fi, face in enumerate(faces):
        c = fcolors[fi]
        for vi in range(4):
            pos.extend(face[vi])
            col.extend(c)
            uv.extend(uvs[vi])
        b = fi * 4
        idx.extend([b, b + 1, b + 2, b, b + 2, b + 3])

    return (np.array(pos, np.float32),
            np.array(col, np.float32),
            np.array(uv,  np.float32),
            np.array(idx, np.uint32))


def make_quad():
    """Квадрат -1..1 для отрисовки круга (форма считается в шейдере)."""
    pos = np.array([-1, -1,  1, -1,  1, 1, -1, 1], np.float32)
    idx = np.array([0, 1, 2,  0, 2, 3], np.uint32)
    return pos, idx

#  Процедурные текстуры

def make_checker_tex(size=64):
    img = np.zeros((size, size, 3), np.uint8)
    for y in range(size):
        for x in range(size):
            if (x // 8 + y // 8) % 2 == 0:
                img[y, x] = [255, 255, 255]
            else:
                img[y, x] = [220,  30,  30]
    return img


def make_stripe_tex(size=64):
    img = np.zeros((size, size, 3), np.uint8)
    for y in range(size):
        for x in range(size):
            if (x // 8) % 2 == 0:
                img[y, x] = [ 30, 200, 100]
            else:
                img[y, x] = [ 50,  50, 180]
    return img


def make_texture(img):
    h, w, _ = img.shape
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0,
                 GL_RGB, GL_UNSIGNED_BYTE, img.tobytes())
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    return tex


#  Шейдеры


# Тетраэдр
VS_TETRA = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

uniform mat4 uMVP;
uniform vec3 uOffset;      // смещение, задаётся с клавиатуры

out vec3 vColor;

void main() {
    vColor    = aColor;
    // Смещение добавляется в мировых координатах (после модели, до вида/проекции)
    gl_Position = uMVP * vec4(aPos + uOffset, 1.0);
}
"""

FS_TETRA = """
#version 330 core
in vec3 vColor;
out vec4 FragColor;
void main() {
    FragColor = vec4(vColor, 1.0);
}
"""

# Куб с одной текстурой
VS_CUBE = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in vec2 aTex;

uniform mat4 uMVP;

out vec3 vColor;
out vec2 vTex;

void main() {
    vColor      = aColor;
    vTex        = aTex;
    gl_Position = uMVP * vec4(aPos, 1.0);
}
"""

FS_CUBE = """
#version 330 core
in vec3 vColor;
in vec2 vTex;

uniform sampler2D uTex;
uniform float     uMix;     // 0 — текстура, 1 — цвет вершин

out vec4 FragColor;

void main() {
    vec4 t = texture(uTex, vTex);
    FragColor = mix(t, vec4(vColor, 1.0), uMix);
}
"""

# Куб с двумя смешанными текстурами
FS_CUBE2 = """
#version 330 core
in vec3 vColor;
in vec2 vTex;

uniform sampler2D uTex1;
uniform sampler2D uTex2;
uniform float     uMix;     // 0 — tex1, 1 — tex2

out vec4 FragColor;

void main() {
    vec4 t1 = texture(uTex1, vTex);
    vec4 t2 = texture(uTex2, vTex);
    FragColor = mix(t1, t2, uMix);
}
"""

# Круг с Hue-градиентом
VS_CIRCLE = """
#version 330 core
layout(location = 0) in vec2 aPos;

uniform mat4 uMVP;
uniform vec2 uScale;        // масштаб по осям

out vec2 vUV;               // локальные координаты (-1..1) до масштаба

void main() {
    vUV = aPos;
    vec2 p = aPos * uScale;
    gl_Position = uMVP * vec4(p, 0.0, 1.0);
}
"""

FS_CIRCLE = """
#version 330 core
in vec2 vUV;
out vec4 FragColor;

// Ручное преобразование HSV → RGB (без готовых функций)
vec3 hsv2rgb(vec3 c) {
    vec4 K = vec4(1.0, 2.0/3.0, 1.0/3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}

void main() {
    // Круг единичного радиуса в локальных координатах
    float r = length(vUV);
    if (r > 1.0) discard;

    // Hue — по углу
    float hue = atan(vUV.y, vUV.x) / (2.0 * 3.14159265) + 0.5;
    vec3  hueColor = hsv2rgb(vec3(hue, 1.0, 1.0));

    // К центру — белый
    FragColor = vec4(mix(vec3(1.0), hueColor, r), 1.0);
}
"""

#  Вспомогательная функция: собрать VAO из VBO

def make_vao_with_vbos(attributes, index_buffer=None):
    """
    attributes: список (data_array, components)
    index_buffer: numpy uint32 массив или None
    Возвращает (vao, vbo_list, ebo)
    """
    vao = glGenVertexArrays(1)
    glBindVertexArray(vao)

    vbos = []
    for loc, (data, comps) in enumerate(attributes):
        vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
        glEnableVertexAttribArray(loc)
        glVertexAttribPointer(loc, comps, GL_FLOAT, GL_FALSE, 0,
                              ctypes.c_void_p(0))
        vbos.append(vbo)

    ebo = None
    if index_buffer is not None:
        ebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                     index_buffer.nbytes, index_buffer, GL_STATIC_DRAW)

    glBindVertexArray(0)
    return vao, vbos, ebo

#  Основная программа

def main():
    pygame.init()
    W, H = 1280, 960
    pygame.display.set_mode((W, H), DOUBLEBUF | OPENGL)
    pygame.display.set_caption("Лабораторная №12 — OpenGL")

    # Печатаем подсказку в консоль
    print("=" * 60)
    print("Лабораторная работа № 12")
    print("=" * 60)
    print("Управление:")
    print("  W/S — тетраэдр по Y,  A/D — по X,  Q/E — по Z")
    print("  ↑/↓ — куб №1: смешение текстуры и цвета вершин")
    print("  ←/→ — куб №2: смешение двух текстур")
    print("  1/2 — масштаб круга по X,  3/4 — по Y")
    print("  ESC — выход")
    print("=" * 60)

    # Компиляция шейдерных программ
    prog_tetra = compileProgram(
        compileShader(VS_TETRA, GL_VERTEX_SHADER),
        compileShader(FS_TETRA, GL_FRAGMENT_SHADER))
    prog_cube = compileProgram(
        compileShader(VS_CUBE, GL_VERTEX_SHADER),
        compileShader(FS_CUBE, GL_FRAGMENT_SHADER))
    prog_cube2 = compileProgram(
        compileShader(VS_CUBE, GL_VERTEX_SHADER),
        compileShader(FS_CUBE2, GL_FRAGMENT_SHADER))
    prog_circle = compileProgram(
        compileShader(VS_CIRCLE, GL_VERTEX_SHADER),
        compileShader(FS_CIRCLE, GL_FRAGMENT_SHADER))

    # VAO: тетраэдр
    t_pos, t_col = make_tetrahedron()
    tetra_vao, _, _ = make_vao_with_vbos([
        (t_pos, 3),
        (t_col, 3),
    ])

    # VAO: куб (общий для обоих кубов)
    c_pos, c_col, c_uv, c_idx = make_cube()
    cube_vao, _, _ = make_vao_with_vbos(
        [(c_pos, 3), (c_col, 3), (c_uv, 2)],
        index_buffer=c_idx)

    # VAO: квадрат для круга
    q_pos, q_idx = make_quad()
    circle_vao, _, _ = make_vao_with_vbos(
        [(q_pos, 2)],
        index_buffer=q_idx)

    # Текстуры
    tex_checker = make_texture(make_checker_tex())
    tex_stripe  = make_texture(make_stripe_tex())

    # Локации юниформов
    u_tetra_mvp   = glGetUniformLocation(prog_tetra,  "uMVP")
    u_tetra_off   = glGetUniformLocation(prog_tetra,  "uOffset")
    u_cube_mvp    = glGetUniformLocation(prog_cube,   "uMVP")
    u_cube_mix    = glGetUniformLocation(prog_cube,   "uMix")
    u_cube_tex    = glGetUniformLocation(prog_cube,   "uTex")
    u_cube2_mvp   = glGetUniformLocation(prog_cube2,  "uMVP")
    u_cube2_mix   = glGetUniformLocation(prog_cube2,  "uMix")
    u_cube2_t1    = glGetUniformLocation(prog_cube2,  "uTex1")
    u_cube2_t2    = glGetUniformLocation(prog_cube2,  "uTex2")
    u_circle_mvp  = glGetUniformLocation(prog_circle, "uMVP")
    u_circle_scale= glGetUniformLocation(prog_circle, "uScale")

    # Состояние (меняется с клавиатуры)
    tetra_offset = np.array([0.0, 0.0, 0.0], np.float32)
    cube1_mix    = 0.5
    cube2_mix    = 0.5
    circle_scale = np.array([1.0, 1.0], np.float32)
    angle        = 0.0

    glEnable(GL_DEPTH_TEST)

    clock = pygame.time.Clock()
    frame = 0
    running = True

    while running:
        # События
        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == KEYDOWN and event.key == K_ESCAPE:
                running = False

        # Клавиатура
        keys = pygame.key.get_pressed()

        mv = 0.04
        if keys[K_w]: tetra_offset[1] += mv
        if keys[K_s]: tetra_offset[1] -= mv
        if keys[K_a]: tetra_offset[0] -= mv
        if keys[K_d]: tetra_offset[0] += mv
        if keys[K_q]: tetra_offset[2] -= mv
        if keys[K_e]: tetra_offset[2] += mv
        tetra_offset = np.clip(tetra_offset, -1.5, 1.5)

        if keys[K_UP]:    cube1_mix = min(1.0, cube1_mix + 0.02)
        if keys[K_DOWN]:  cube1_mix = max(0.0, cube1_mix - 0.02)
        if keys[K_RIGHT]: cube2_mix = min(1.0, cube2_mix + 0.02)
        if keys[K_LEFT]:  cube2_mix = max(0.0, cube2_mix - 0.02)

        if keys[K_1]: circle_scale[0] = min(2.0, circle_scale[0] + 0.02)
        if keys[K_2]: circle_scale[0] = max(0.1, circle_scale[0] - 0.02)
        if keys[K_3]: circle_scale[1] = min(2.0, circle_scale[1] + 0.02)
        if keys[K_4]: circle_scale[1] = max(0.1, circle_scale[1] - 0.02)

        angle += 0.008

        # Очистка кадра
        glDisable(GL_SCISSOR_TEST)
        glViewport(0, 0, W, H)
        glClearColor(0.05, 0.05, 0.07, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glEnable(GL_SCISSOR_TEST)

        hw, hh = W // 2, H // 2

        #  Viewport 1 (сверху слева): Тетраэдр
        glViewport(0, hh, hw, hh)
        glScissor(0, hh, hw, hh)
        glClearColor(0.10, 0.10, 0.16, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        proj = perspective(np.radians(50), hw / hh, 0.1, 100.0)
        view = lookAt([3.0, 2.0, 4.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        mvp  = proj @ view

        glUseProgram(prog_tetra)
        glUniformMatrix4fv(u_tetra_mvp, 1, GL_TRUE, mvp)
        glUniform3fv(u_tetra_off, 1, tetra_offset)
        glBindVertexArray(tetra_vao)
        glDrawArrays(GL_TRIANGLES, 0, 12)

        #  Viewport 2 (сверху справа): Куб с текстурой
        glViewport(hw, hh, hw, hh)
        glScissor(hw, hh, hw, hh)
        glClearColor(0.08, 0.12, 0.08, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        proj  = perspective(np.radians(50), hw / hh, 0.1, 100.0)
        view  = lookAt([2.5, 2.5, 4.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        model = rotY(angle) @ rotX(0.3)
        mvp   = proj @ view @ model

        glUseProgram(prog_cube)
        glUniformMatrix4fv(u_cube_mvp, 1, GL_TRUE, mvp)
        glUniform1f(u_cube_mix, cube1_mix)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, tex_checker)
        glUniform1i(u_cube_tex, 0)
        glBindVertexArray(cube_vao)
        glDrawElements(GL_TRIANGLES, 36, GL_UNSIGNED_INT, None)

        #  Viewport 3 (снизу слева): Куб с двумя текстурами
        glViewport(0, 0, hw, hh)
        glScissor(0, 0, hw, hh)
        glClearColor(0.12, 0.08, 0.12, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        proj  = perspective(np.radians(50), hw / hh, 0.1, 100.0)
        view  = lookAt([2.5, 2.5, 4.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        model = rotY(-angle) @ rotX(0.3)
        mvp   = proj @ view @ model

        glUseProgram(prog_cube2)
        glUniformMatrix4fv(u_cube2_mvp, 1, GL_TRUE, mvp)
        glUniform1f(u_cube2_mix, cube2_mix)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, tex_checker)
        glUniform1i(u_cube2_t1, 0)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, tex_stripe)
        glUniform1i(u_cube2_t2, 1)
        glBindVertexArray(cube_vao)
        glDrawElements(GL_TRIANGLES, 36, GL_UNSIGNED_INT, None)

        #  Viewport 4 (снизу справа): Круг с Hue-градиентом
        glViewport(hw, 0, hw, hh)
        glScissor(hw, 0, hw, hh)
        glClearColor(0.06, 0.06, 0.06, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glDisable(GL_DEPTH_TEST)

        # Ортографическая матрица с поправкой на соотношение сторон,
        # чтобы единичный круг выглядел круглым
        aspect = hw / hh
        ortho = np.eye(4, dtype=np.float32)
        if aspect >= 1.0:
            ortho[0, 0] = 1.0 / aspect
        else:
            ortho[1, 1] = aspect

        glUseProgram(prog_circle)
        glUniformMatrix4fv(u_circle_mvp, 1, GL_TRUE, ortho)
        glUniform2fv(u_circle_scale, 1, circle_scale)
        glBindVertexArray(circle_vao)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)

        glEnable(GL_DEPTH_TEST)

        # Заголовок окна как «UI-строка состояния»
        if frame % 10 == 0:
            pygame.display.set_caption(
                f"Лаб.12 | Тетраэдр: ({tetra_offset[0]:+.2f}, "
                f"{tetra_offset[1]:+.2f}, {tetra_offset[2]:+.2f})  "
                f"| Куб1: mix={cube1_mix:.2f}  "
                f"| Куб2: mix={cube2_mix:.2f}  "
                f"| Круг: ({circle_scale[0]:.2f} x {circle_scale[1]:.2f})"
            )

        pygame.display.flip()
        clock.tick(60)
        frame += 1

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()