// ============================================================
//  Delivery Airship — OpenGL 3.3, SFML 3, GLEW, stb_image.
//  Часть моделей/текстур — из OBJ/PNG/JPG, часть — процедурные.
//  Матрицы float[16] в стиле Lab 13.
// ============================================================
#include <GL/glew.h>
#include <SFML/Window.hpp>
#include <SFML/OpenGL.hpp>

#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

// ============================================================
//  Мини-математика
// ============================================================
struct Vec3 { float x, y, z; };
struct Vec2 { float u, v; };

Vec3 addVec3(const Vec3& a, const Vec3& b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
Vec3 subVec3(const Vec3& a, const Vec3& b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
Vec3 mulVec3(const Vec3& a, float s) { return { a.x * s, a.y * s, a.z * s }; }
float dotVec3(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 crossVec3(const Vec3& a, const Vec3& b) {
    return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}
Vec3 normalizeVec3(const Vec3& v) {
    float len = std::sqrt(dotVec3(v, v));
    return len > 1e-6f ? Vec3{ v.x / len, v.y / len, v.z / len } : Vec3{ 0, 0, 0 };
}
Vec3 rotateYVec(const Vec3& v, float angleRad) {
    float c = std::cos(angleRad), s = std::sin(angleRad);
    return { v.x * c + v.z * s, v.y, -v.x * s + v.z * c };
}

// ---------- Матрицы 4x4 ----------
void makeIdentity(float* m) {
    for (int i = 0; i < 16; ++i) m[i] = 0.0f;
    m[0] = m[5] = m[10] = m[15] = 1.0f;
}
void makePerspective(float* m, float fovDeg, float aspect, float nearP, float farP) {
    float f = 1.0f / std::tan(fovDeg * 3.14159265f / 360.0f);
    for (int i = 0; i < 16; ++i) m[i] = 0.0f;
    m[0] = f / aspect;
    m[5] = f;
    m[10] = (farP + nearP) / (nearP - farP);
    m[11] = -1.0f;
    m[14] = (2.0f * farP * nearP) / (nearP - farP);
}
void multiplyMat4(float* out, const float* a, const float* b) {
    float tmp[16];
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r)
            tmp[c * 4 + r] =
            a[0 * 4 + r] * b[c * 4 + 0] +
            a[1 * 4 + r] * b[c * 4 + 1] +
            a[2 * 4 + r] * b[c * 4 + 2] +
            a[3 * 4 + r] * b[c * 4 + 3];
    for (int i = 0; i < 16; ++i) out[i] = tmp[i];
}
void makeLookAt(float* m, const Vec3& eye, const Vec3& center, const Vec3& up) {
    Vec3 f = normalizeVec3(subVec3(center, eye));
    Vec3 s = normalizeVec3(crossVec3(f, up));
    Vec3 u = crossVec3(s, f);
    m[0] = s.x; m[4] = s.y; m[8] = s.z; m[12] = -dotVec3(s, eye);
    m[1] = u.x; m[5] = u.y; m[9] = u.z; m[13] = -dotVec3(u, eye);
    m[2] = -f.x; m[6] = -f.y; m[10] = -f.z; m[14] = dotVec3(f, eye);
    m[3] = m[7] = m[11] = 0.0f; m[15] = 1.0f;
}
void makeTranslate(float* m, float x, float y, float z) {
    makeIdentity(m);
    m[12] = x; m[13] = y; m[14] = z;
}
void makeScale(float* m, float sx, float sy, float sz) {
    for (int i = 0; i < 16; ++i) m[i] = 0.0f;
    m[0] = sx; m[5] = sy; m[10] = sz; m[15] = 1.0f;
}
void makeRotateY(float* m, float angleRad) {
    float c = std::cos(angleRad), s = std::sin(angleRad);
    makeIdentity(m);
    m[0] = c; m[2] = -s;
    m[8] = s; m[10] = c;
}
void makeBasis(float* m, const Vec3& r, const Vec3& u, const Vec3& f) {
    m[0] = r.x; m[1] = r.y; m[2] = r.z; m[3] = 0;
    m[4] = u.x; m[5] = u.y; m[6] = u.z; m[7] = 0;
    m[8] = -f.x; m[9] = -f.y; m[10] = -f.z; m[11] = 0;
    m[12] = 0;   m[13] = 0;   m[14] = 0;    m[15] = 1;
}

// ============================================================
//  Вершина и меш
// ============================================================
struct Vertex {
    float x, y, z;
    float nx, ny, nz;
    float u, v;
};

struct Mesh {
    GLuint VAO = 0, VBO = 0, EBO = 0;
    int indexCount = 0;
    int vertexCount = 0;
    GLuint texture = 0;
    bool useElements = true;
    float minY = 0.0f;   // <-- нижняя точка модели (для установки на землю)
};

// ============================================================
//  Шейдеры
// ============================================================
const char* VS_Scene = R"(
#version 330
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;

uniform mat4 uModel;
uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;

void main() {
    vec4 wp = uModel * vec4(aPos, 1.0);
    vWorldPos = wp.xyz;
    vNormal = mat3(transpose(inverse(uModel))) * aNormal;
    vUV = aUV;
    gl_Position = uViewProj * wp;
}
)";

const char* FS_Scene = R"(
#version 330
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;

uniform sampler2D uTex;
uniform vec3 uLightDir;
uniform vec3 uLightColor;
uniform vec3 uViewPos;
uniform int  uIsTarget;
uniform float uTime;

out vec4 color;

void main() {
    vec3 tex = texture(uTex, vUV).rgb;
    vec3 N = normalize(vNormal);
    vec3 L = normalize(-uLightDir);
    vec3 V = normalize(uViewPos - vWorldPos);
    vec3 H = normalize(L + V);

    float diff = max(dot(N, L), 0.0);
    float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.35;
    float amb  = 0.25;

    vec3 lit = (amb + diff) * uLightColor * tex + spec * vec3(1.0);

    if (uIsTarget == 1) {
        vec2 d = vUV - vec2(0.5);
        float r = length(d) * 2.0;
        float t = fract(r - uTime * 0.5);
        float stripes = step(0.5, fract(t * 4.0));
        vec3 targetCol = mix(vec3(1.0, 0.0, 0.0), vec3(1.0, 1.0, 1.0), stripes);
        lit = targetCol * (amb + diff);
    }

    color = vec4(lit, 1.0);
}
)";

// ============================================================
//  Глобальные идентификаторы
// ============================================================
GLuint Program;
GLint  UniModel, UniViewProj, UniTex, UniLightDir, UniLightColor, UniViewPos, UniIsTarget, UniTime;

// ============================================================
//  Утилиты шейдеров
// ============================================================
void checkOpenGLerror() {
    GLenum err;
    while ((err = glGetError()) != GL_NO_ERROR)
        std::cout << "OpenGL error: 0x" << std::hex << err << std::endl;
}

void ShaderLog(GLuint s) {
    GLint len = 0;
    glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
    if (len > 1) {
        std::vector<char> log(len);
        glGetShaderInfoLog(s, len, nullptr, log.data());
        std::cout << "InfoLog: " << log.data() << std::endl;
    }
}

GLuint MakeProgram(const char* vsSrc, const char* fsSrc) {
    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vs, 1, &vsSrc, nullptr);
    glCompileShader(vs); ShaderLog(vs);

    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fs, 1, &fsSrc, nullptr);
    glCompileShader(fs); ShaderLog(fs);

    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);

    GLint ok; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) std::cout << "link error\n";

    glDeleteShader(vs);
    glDeleteShader(fs);
    return p;
}

// ============================================================
//  Загрузка текстуры (PNG/JPG)
// ============================================================
GLuint LoadTexture(const std::string& path) {
    int w, h, ch;
    stbi_set_flip_vertically_on_load(true);
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &ch, 0);
    if (!data) {
        std::cout << "Cannot load texture: " << path << "\n";
        return 0;
    }
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    GLenum fmt = (ch == 4) ? GL_RGBA : GL_RGB;
    glTexImage2D(GL_TEXTURE_2D, 0, fmt, w, h, 0, fmt, GL_UNSIGNED_BYTE, data);
    glGenerateMipmap(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);
    stbi_image_free(data);
    return tex;
}

// ============================================================
//  Процедурные текстуры
// ============================================================
GLuint CreateGrassTexture(int size = 128, unsigned seed = 7) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(0.0f, 1.0f);
    std::vector<unsigned char> data(size * size * 3);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) {
            float n = d(rng);
            float g = 0.40f + 0.30f * n;
            Vec3 c = { g * 0.55f, g, g * 0.40f };
            int idx = (y * size + x) * 3;
            data[idx + 0] = (unsigned char)(c.x * 255);
            data[idx + 1] = (unsigned char)(c.y * 255);
            data[idx + 2] = (unsigned char)(c.z * 255);
        }
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, size, size, 0, GL_RGB, GL_UNSIGNED_BYTE, data.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

GLuint CreateStripesTexture(int size, int stripes, Vec3 c1, Vec3 c2) {
    std::vector<unsigned char> data(size * size * 3);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) {
            int cx = x * stripes / size;
            Vec3 c = (cx % 2 == 0) ? c1 : c2;
            int idx = (y * size + x) * 3;
            data[idx + 0] = (unsigned char)(c.x * 255);
            data[idx + 1] = (unsigned char)(c.y * 255);
            data[idx + 2] = (unsigned char)(c.z * 255);
        }
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, size, size, 0, GL_RGB, GL_UNSIGNED_BYTE, data.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

GLuint CreateFirTexture(int size = 64, unsigned seed = 5) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(0.0f, 1.0f);
    std::vector<unsigned char> data(size * size * 3);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) {
            float n = d(rng);
            Vec3 c = { 0.05f + 0.10f * n, 0.35f + 0.25f * n, 0.10f + 0.05f * n };
            int idx = (y * size + x) * 3;
            data[idx + 0] = (unsigned char)(c.x * 255);
            data[idx + 1] = (unsigned char)(c.y * 255);
            data[idx + 2] = (unsigned char)(c.z * 255);
        }
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, size, size, 0, GL_RGB, GL_UNSIGNED_BYTE, data.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

GLuint CreateCloudTexture(int size = 64, unsigned seed = 99) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(0.75f, 1.0f);
    std::vector<unsigned char> data(size * size * 3);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) {
            float v = d(rng);
            int idx = (y * size + x) * 3;
            data[idx + 0] = data[idx + 1] = data[idx + 2] = (unsigned char)(v * 255);
        }
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, size, size, 0, GL_RGB, GL_UNSIGNED_BYTE, data.data());
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

GLuint CreatePackageTexture(int size = 32) {
    std::vector<unsigned char> data(size * size * 3);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) {
            bool ribbon = (x > size / 2 - 2 && x < size / 2 + 2) || (y > size / 2 - 2 && y < size / 2 + 2);
            Vec3 c = ribbon ? Vec3{ 0.95f, 0.85f, 0.4f } : Vec3{ 0.75f, 0.5f, 0.25f };
            int idx = (y * size + x) * 3;
            data[idx + 0] = (unsigned char)(c.x * 255);
            data[idx + 1] = (unsigned char)(c.y * 255);
            data[idx + 2] = (unsigned char)(c.z * 255);
        }
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, size, size, 0, GL_RGB, GL_UNSIGNED_BYTE, data.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

// ============================================================
//  Загрузка OBJ с нормализацией и запоминанием minY
// ============================================================
int fixObjIndex(int idx, int n) {
    return idx > 0 ? idx - 1 : (idx < 0 ? n + idx : -1);
}

Mesh LoadOBJ(const std::string& path, GLuint tex, float normalizeSize = 1.0f) {
    std::ifstream in(path);
    if (!in.is_open()) {
        std::cout << "Cannot open OBJ: " << path << "\n";
        return {};
    }

    std::vector<Vec3> pos;
    std::vector<Vec2> uv;
    std::vector<Vec3> norm;
    std::vector<Vertex> verts;
    std::vector<unsigned int> indices;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;

        if (tag == "v") {
            Vec3 p{ 0,0,0 };
            iss >> p.x >> p.y >> p.z;
            pos.push_back(p);
        }
        else if (tag == "vt") {
            Vec2 t{ 0,0 };
            iss >> t.u >> t.v;
            uv.push_back(t);
        }
        else if (tag == "vn") {
            Vec3 n{ 0,0,1 };
            iss >> n.x >> n.y >> n.z;
            norm.push_back(n);
        }
        else if (tag == "f") {
            struct Idx { int v = -1, vt = -1, vn = -1; };
            std::vector<Idx> face;
            std::string tok;
            while (iss >> tok) {
                Idx id;
                size_t s1 = tok.find('/');
                if (s1 == std::string::npos) {
                    id.v = fixObjIndex(std::stoi(tok), (int)pos.size());
                }
                else {
                    std::string vs = tok.substr(0, s1);
                    if (!vs.empty()) id.v = fixObjIndex(std::stoi(vs), (int)pos.size());

                    size_t s2 = tok.find('/', s1 + 1);
                    if (s2 == std::string::npos) {
                        std::string ts = tok.substr(s1 + 1);
                        if (!ts.empty()) id.vt = fixObjIndex(std::stoi(ts), (int)uv.size());
                    }
                    else {
                        std::string ts = tok.substr(s1 + 1, s2 - s1 - 1);
                        if (!ts.empty()) id.vt = fixObjIndex(std::stoi(ts), (int)uv.size());

                        std::string ns = tok.substr(s2 + 1);
                        if (!ns.empty()) id.vn = fixObjIndex(std::stoi(ns), (int)norm.size());
                    }
                }
                face.push_back(id);
            }

            for (size_t i = 1; i + 1 < face.size(); ++i) {
                Idx tri[3] = { face[0], face[i], face[i + 1] };
                for (int k = 0; k < 3; ++k) {
                    Vec3 p = (tri[k].v >= 0 && tri[k].v < (int)pos.size())
                        ? pos[tri[k].v] : Vec3{ 0,0,0 };
                    Vec2 t = (tri[k].vt >= 0 && tri[k].vt < (int)uv.size())
                        ? uv[tri[k].vt] : Vec2{ 0,0 };
                    Vec3 n = (tri[k].vn >= 0 && tri[k].vn < (int)norm.size())
                        ? norm[tri[k].vn] : Vec3{ 0,1,0 };
                    verts.push_back({ p.x, p.y, p.z, n.x, n.y, n.z, t.u, t.v });
                    indices.push_back((unsigned int)indices.size());
                }
            }
        }
    }

    if (verts.empty()) {
        std::cout << "Empty OBJ: " << path << "\n";
        return {};
    }

    // ---------- Нормализация ----------
    float appliedScale = 1.0f;
    if (normalizeSize > 0.0f) {
        Vec3 mn = { verts[0].x, verts[0].y, verts[0].z };
        Vec3 mx = mn;
        for (const auto& v : verts) {
            if (v.x < mn.x) mn.x = v.x;
            if (v.y < mn.y) mn.y = v.y;
            if (v.z < mn.z) mn.z = v.z;
            if (v.x > mx.x) mx.x = v.x;
            if (v.y > mx.y) mx.y = v.y;
            if (v.z > mx.z) mx.z = v.z;
        }
        Vec3 center = {
            (mn.x + mx.x) * 0.5f,
            (mn.y + mx.y) * 0.5f,
            (mn.z + mx.z) * 0.5f
        };
        float dx = mx.x - mn.x;
        float dy = mx.y - mn.y;
        float dz = mx.z - mn.z;
        float maxDim = std::max(dx, std::max(dy, dz));
        appliedScale = (maxDim > 1e-6f) ? (normalizeSize / maxDim) : 1.0f;

        for (auto& v : verts) {
            v.x = (v.x - center.x) * appliedScale;
            v.y = (v.y - center.y) * appliedScale;
            v.z = (v.z - center.z) * appliedScale;
        }
    }

    // ---------- Ищем minY после нормализации ----------
    float minY = 1e9f;
    for (const auto& v : verts) if (v.y < minY) minY = v.y;

    std::cout << "Loaded " << path
        << "  verts=" << verts.size()
        << "  indices=" << indices.size()
        << "  normScale=" << appliedScale
        << "  minY=" << minY << "\n";

    Mesh m;
    m.indexCount = (int)indices.size();
    m.vertexCount = (int)verts.size();
    m.texture = tex;
    m.useElements = true;
    m.minY = minY;

    glGenVertexArrays(1, &m.VAO);
    glGenBuffers(1, &m.VBO);
    glGenBuffers(1, &m.EBO);

    glBindVertexArray(m.VAO);

    glBindBuffer(GL_ARRAY_BUFFER, m.VBO);
    glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(Vertex), verts.data(), GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m.EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(unsigned int),
        indices.data(), GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, x));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, nx));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, u));

    glBindVertexArray(0);
    checkOpenGLerror();
    return m;
}

// ============================================================
//  Процедурные меши
// ============================================================
Mesh MakeMesh(const std::vector<Vertex>& verts, GLuint tex) {
    Mesh m;
    m.vertexCount = (int)verts.size();
    m.texture = tex;
    m.useElements = false;

    float minY = 1e9f;
    for (const auto& v : verts) if (v.y < minY) minY = v.y;
    m.minY = minY;

    glGenVertexArrays(1, &m.VAO);
    glGenBuffers(1, &m.VBO);
    glBindVertexArray(m.VAO);
    glBindBuffer(GL_ARRAY_BUFFER, m.VBO);
    glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(Vertex), verts.data(), GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, x));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, nx));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, u));

    glBindVertexArray(0);
    return m;
}

std::vector<Vertex> CubeVerts(float size = 1.0f) {
    float h = size * 0.5f;
    std::vector<Vertex> v;
    auto addFace = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 n) {
        v.push_back({ a.x,a.y,a.z, n.x,n.y,n.z, 0,0 });
        v.push_back({ b.x,b.y,b.z, n.x,n.y,n.z, 1,0 });
        v.push_back({ c.x,c.y,c.z, n.x,n.y,n.z, 1,1 });
        v.push_back({ a.x,a.y,a.z, n.x,n.y,n.z, 0,0 });
        v.push_back({ c.x,c.y,c.z, n.x,n.y,n.z, 1,1 });
        v.push_back({ d.x,d.y,d.z, n.x,n.y,n.z, 0,1 });
        };
    addFace({ -h,-h, h }, { h,-h, h }, { h, h, h }, { -h, h, h }, { 0, 0, 1 });
    addFace({ h,-h,-h }, { -h,-h,-h }, { -h, h,-h }, { h, h,-h }, { 0, 0,-1 });
    addFace({ -h,-h,-h }, { -h,-h, h }, { -h, h, h }, { -h, h,-h }, { -1, 0, 0 });
    addFace({ h,-h, h }, { h,-h,-h }, { h, h,-h }, { h, h, h }, { 1, 0, 0 });
    addFace({ -h, h, h }, { h, h, h }, { h, h,-h }, { -h, h,-h }, { 0, 1, 0 });
    addFace({ -h,-h,-h }, { h,-h,-h }, { h,-h, h }, { -h,-h, h }, { 0,-1, 0 });
    return v;
}

std::vector<Vertex> PlaneVerts(float size, int cells) {
    std::vector<Vertex> v;
    float h = size * 0.5f;
    for (int i = 0; i < cells; ++i) {
        for (int j = 0; j < cells; ++j) {
            float x0 = -h + size * i / cells;
            float x1 = -h + size * (i + 1) / cells;
            float z0 = -h + size * j / cells;
            float z1 = -h + size * (j + 1) / cells;
            Vec3 n = { 0,1,0 };
            v.push_back({ x0,0,z0, n.x,n.y,n.z, (float)i / cells, (float)j / cells });
            v.push_back({ x1,0,z0, n.x,n.y,n.z, (float)(i + 1) / cells, (float)j / cells });
            v.push_back({ x1,0,z1, n.x,n.y,n.z, (float)(i + 1) / cells, (float)(j + 1) / cells });
            v.push_back({ x0,0,z0, n.x,n.y,n.z, (float)i / cells, (float)j / cells });
            v.push_back({ x1,0,z1, n.x,n.y,n.z, (float)(i + 1) / cells, (float)(j + 1) / cells });
            v.push_back({ x0,0,z1, n.x,n.y,n.z, (float)i / cells, (float)(j + 1) / cells });
        }
    }
    return v;
}

std::vector<Vertex> SphereVerts(float r, int rings = 14, int sectors = 20) {
    std::vector<Vertex> v;
    for (int i = 0; i < rings; ++i) {
        float t0 = 3.14159265f * i / rings;
        float t1 = 3.14159265f * (i + 1) / rings;
        for (int j = 0; j < sectors; ++j) {
            float p0 = 2 * 3.14159265f * j / sectors;
            float p1 = 2 * 3.14159265f * (j + 1) / sectors;
            auto P = [&](float t, float p) {
                return Vec3{ r * std::sin(t) * std::cos(p), r * std::cos(t), r * std::sin(t) * std::sin(p) };
                };
            Vec3 a = P(t0, p0), b = P(t1, p0), c = P(t1, p1), d = P(t0, p1);
            Vec3 na = normalizeVec3(a), nb = normalizeVec3(b), nc = normalizeVec3(c), nd = normalizeVec3(d);
            v.push_back({ a.x,a.y,a.z, na.x,na.y,na.z, (float)j / sectors, (float)i / rings });
            v.push_back({ b.x,b.y,b.z, nb.x,nb.y,nb.z, (float)j / sectors, (float)(i + 1) / rings });
            v.push_back({ c.x,c.y,c.z, nc.x,nc.y,nc.z, (float)(j + 1) / sectors, (float)(i + 1) / rings });
            v.push_back({ a.x,a.y,a.z, na.x,na.y,na.z, (float)j / sectors, (float)i / rings });
            v.push_back({ c.x,c.y,c.z, nc.x,nc.y,nc.z, (float)(j + 1) / sectors, (float)(i + 1) / rings });
            v.push_back({ d.x,d.y,d.z, nd.x,nd.y,nd.z, (float)(j + 1) / sectors, (float)i / rings });
        }
    }
    return v;
}

std::vector<Vertex> AirshipVerts() {
    std::vector<Vertex> v;
    auto append = [&](const std::vector<Vertex>& part, float dx, float dy, float dz) {
        for (auto p : part) { p.x += dx; p.y += dy; p.z += dz; v.push_back(p); }
        };
    append(SphereVerts(1.0f, 16, 24), 0, 0, 0);
    append(CubeVerts(0.45f), 0, -1.05f, 0);
    return v;
}

// ============================================================
//  Модели
// ============================================================
Mesh fieldMesh, treeMesh, airshipMesh, targetMesh, decorHouseMesh, decor1Mesh, decor2Mesh, cloudMesh, balloonMesh, packageMesh;

// ============================================================
//  Сцена
// ============================================================
Vec3 g_airshipPos = { 0.0f, 10.0f, 0.0f };
Vec3 g_airshipDir = { 0.0f, 0.0f, -1.0f };
float g_time = 0.0f;

struct Placed { Vec3 pos; float scale; float rotY; };
std::vector<Placed> g_targets, g_decorHouse, g_decor1, g_decor2, g_balloons;

struct Cloud { Vec3 base; float phase, amp, speed; };
std::vector<Cloud> g_clouds;

struct Package { Vec3 pos; bool alive; };
std::vector<Package> g_packages;

// ============================================================
//  Отрисовка меша
// ============================================================
void DrawMesh(const Mesh& m, const float* model, bool isTarget = false) {
    if (m.vertexCount == 0) return;
    glUniformMatrix4fv(UniModel, 1, GL_FALSE, model);
    glUniform1i(UniIsTarget, isTarget ? 1 : 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, m.texture);
    glBindVertexArray(m.VAO);
    if (m.useElements)
        glDrawElements(GL_TRIANGLES, m.indexCount, GL_UNSIGNED_INT, nullptr);
    else
        glDrawArrays(GL_TRIANGLES, 0, m.vertexCount);
    glBindVertexArray(0);
}

// ============================================================
//  Отрисовка стоящей на земле модели:
//  поднимает на -minY*scale, чтобы низ был ровно на y=0
// ============================================================
void DrawMeshOnGround(const Mesh& m, float x, float z, float scale, float rotY, bool isTarget = false) {
    float T[16], R[16], S[16], M[16], TR[16];
    makeTranslate(T, x, -m.minY * scale, z);
    makeRotateY(R, rotY);
    makeScale(S, scale, scale, scale);
    multiplyMat4(TR, T, R);
    multiplyMat4(M, TR, S);
    DrawMesh(m, M, isTarget);
}

// ============================================================
//  main
// ============================================================
int main() {
    sf::ContextSettings settings;
    settings.depthBits = 24;
    settings.majorVersion = 3;
    settings.minorVersion = 3;

    sf::Window window(sf::VideoMode({ 1200, 800 }), "Delivery Airship (OBJ + procedural)",
        sf::Style::Default, sf::State::Windowed, settings);
    window.setVerticalSyncEnabled(true);
    window.setActive(true);

    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) return -1;
    checkOpenGLerror();

    // ---------- Шейдеры ----------
    Program = MakeProgram(VS_Scene, FS_Scene);
    UniModel = glGetUniformLocation(Program, "uModel");
    UniViewProj = glGetUniformLocation(Program, "uViewProj");
    UniTex = glGetUniformLocation(Program, "uTex");
    UniLightDir = glGetUniformLocation(Program, "uLightDir");
    UniLightColor = glGetUniformLocation(Program, "uLightColor");
    UniViewPos = glGetUniformLocation(Program, "uViewPos");
    UniIsTarget = glGetUniformLocation(Program, "uIsTarget");
    UniTime = glGetUniformLocation(Program, "uTime");

    // ---------- Текстуры ----------
    GLuint texTargetHouse = LoadTexture("house.png");
    GLuint texDecorHouse = LoadTexture("decor_house.png");
    GLuint texDecor1 = LoadTexture("decor1.png");
    GLuint texDecor2 = LoadTexture("decor2.png");         // у тебя есть
    GLuint texBalloon = LoadTexture("balloon.png");         // у тебя ballon.png
    GLuint texTree = LoadTexture("tree.png");

    // Процедурные:
    GLuint texField = CreateGrassTexture();
    GLuint texAirship = CreateStripesTexture(64, 8, { 0.85f,0.9f,1.0f }, { 0.8f,0.15f,0.15f });
    GLuint texCloud = CreateCloudTexture();
    GLuint texPackage = CreatePackageTexture();

    // ---------- Меши ----------
    fieldMesh = MakeMesh(PlaneVerts(50.0f, 20), texField);
    airshipMesh = MakeMesh(AirshipVerts(), texAirship);
    packageMesh = MakeMesh(CubeVerts(0.4f), texPackage);

    // OBJ — с увеличенными размерами и нормализацией:
    treeMesh = LoadOBJ("tree.obj", texTree, 4.5f);
    targetMesh = LoadOBJ("house.obj", texTargetHouse, 3.0f);
    decorHouseMesh = LoadOBJ("decor_house.obj", texDecorHouse, 3.0f);
    decor1Mesh = LoadOBJ("decor1.obj", texDecor1, 2.5f);
    decor2Mesh = LoadOBJ("decor2.obj", texDecor2, 2.5f);
    cloudMesh = LoadOBJ("cloud.obj", texCloud, 4.0f);
    balloonMesh = LoadOBJ("balloon.obj", texBalloon, 2.0f);

    // ---------- Случайное размещение ----------
    std::mt19937 rng(42);
    auto rnd = [&](float a, float b) {
        std::uniform_real_distribution<float> d(a, b);
        return d(rng);
        };

    g_targets.resize(5);
    for (auto& t : g_targets) {
        t.pos = { rnd(-18, 18), 0.0f, rnd(-18, 18) };
        t.scale = 1.0f;
        t.rotY = rnd(0, 6.28f);
    }

    g_decorHouse.resize(3);
    for (auto& d : g_decorHouse) {
        d.pos = { rnd(-20, 20), 0.0f, rnd(-20, 20) };
        d.scale = 1.0f;
        d.rotY = rnd(0, 6.28f);
    }

    g_decor1.resize(4);
    for (auto& d : g_decor1) {
        d.pos = { rnd(-20, 20), 0.0f, rnd(-20, 20) };
        d.scale = 1.0f;
        d.rotY = rnd(0, 6.28f);
    }
    g_decor2.resize(4);
    for (auto& d : g_decor2) {
        d.pos = { rnd(-20, 20), 0.0f, rnd(-20, 20) };
        d.scale = 1.0f;
        d.rotY = rnd(0, 6.28f);
    }

    g_clouds.resize(6);
    for (auto& c : g_clouds) {
        c.base = { rnd(-25, 25), rnd(15, 22), rnd(-25, 25) };
        c.phase = rnd(0, 6.28f);
        c.amp = rnd(2.0f, 5.0f);
        c.speed = rnd(0.3f, 0.8f);
    }

    g_balloons.resize(3);
    for (auto& b : g_balloons) {
        b.pos = { rnd(-22, 22), rnd(6, 12), rnd(-22, 22) };
        b.scale = 1.0f;
        b.rotY = 0.0f;
    }

    glEnable(GL_DEPTH_TEST);
    glClearColor(0.5f, 0.7f, 1.0f, 1.0f);

    sf::Clock clock;

    while (window.isOpen()) {
        while (const std::optional event = window.pollEvent()) {
            if (const auto* r = event->getIf<sf::Event::Resized>())
                glViewport(0, 0, r->size.x, r->size.y);
            else if (event->is<sf::Event::Closed>())
                window.close();
            else if (const auto* k = event->getIf<sf::Event::KeyPressed>()) {
                if (k->code == sf::Keyboard::Key::Escape) window.close();
                if (k->code == sf::Keyboard::Key::Space)
                    g_packages.push_back({ g_airshipPos, true });
            }
        }

        float dt = clock.restart().asSeconds();
        if (dt > 0.1f) dt = 0.1f;
        g_time += dt;

        // ---------- Управление ----------
        float speed = 6.0f;
        if (sf::Keyboard::isKeyPressed(sf::Keyboard::Key::W))
            g_airshipPos = addVec3(g_airshipPos, mulVec3(g_airshipDir, speed * dt));
        if (sf::Keyboard::isKeyPressed(sf::Keyboard::Key::S))
            g_airshipPos = subVec3(g_airshipPos, mulVec3(g_airshipDir, speed * dt));
        if (sf::Keyboard::isKeyPressed(sf::Keyboard::Key::A))
            g_airshipDir = rotateYVec(g_airshipDir, 1.57f * dt);
        if (sf::Keyboard::isKeyPressed(sf::Keyboard::Key::D))
            g_airshipDir = rotateYVec(g_airshipDir, -1.57f * dt);

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        auto size = window.getSize();
        float aspect = (float)size.x / (float)size.y;

        // ---------- Камера сзади-сверху ----------
        Vec3 camPos = subVec3(g_airshipPos, mulVec3(g_airshipDir, 12.0f));
        camPos = addVec3(camPos, Vec3{ 0, 8, 0 });
        Vec3 target = addVec3(g_airshipPos, mulVec3(g_airshipDir, 5.0f));

        float view[16], proj[16], viewProj[16];
        makePerspective(proj, 60.0f, aspect, 0.1f, 300.0f);
        makeLookAt(view, camPos, target, Vec3{ 0, 1, 0 });
        multiplyMat4(viewProj, proj, view);

        glUseProgram(Program);
        glUniformMatrix4fv(UniViewProj, 1, GL_FALSE, viewProj);
        glUniform3f(UniLightDir, -0.5f, -1.0f, -0.3f);
        glUniform3f(UniLightColor, 1.0f, 1.0f, 0.9f);
        glUniform3f(UniViewPos, camPos.x, camPos.y, camPos.z);
        glUniform1f(UniTime, g_time);
        glUniform1i(UniTex, 0);

        // ---------- Поле ----------
        {
            float M[16];
            makeIdentity(M);
            DrawMesh(fieldMesh, M);
        }

        // ---------- Ёлка (на земле) ----------
        DrawMeshOnGround(treeMesh, 0.0f, -8.0f, 1.0f, 0.0f);

        // ---------- Дирижабль ----------
        {
            Vec3 fwd = normalizeVec3(g_airshipDir);
            Vec3 up = { 0,1,0 };
            Vec3 right = normalizeVec3(crossVec3(fwd, up));
            Vec3 realUp = crossVec3(right, fwd);

            float T[16], B[16], S[16], M[16];
            makeTranslate(T, g_airshipPos.x, g_airshipPos.y, g_airshipPos.z);
            makeBasis(B, right, realUp, fwd);
            makeScale(S, 1.5f, 1.0f, 3.0f);
            multiplyMat4(M, T, B);
            multiplyMat4(M, M, S);
            DrawMesh(airshipMesh, M);
        }

        // ---------- Цели-домики (на земле) ----------
        for (auto& t : g_targets) {
            DrawMeshOnGround(targetMesh, t.pos.x, t.pos.z, t.scale, t.rotY, true);
        }

        // ---------- Декоративный домик (на земле) ----------
        for (auto& d : g_decorHouse) {
            DrawMeshOnGround(decorHouseMesh, d.pos.x, d.pos.z, d.scale, d.rotY);
        }

        // ---------- Декорация 1 (на земле) ----------
        for (auto& d : g_decor1) {
            DrawMeshOnGround(decor1Mesh, d.pos.x, d.pos.z, d.scale, d.rotY);
        }

        // ---------- Декорация 2 (на земле) ----------
        for (auto& d : g_decor2) {
            DrawMeshOnGround(decor2Mesh, d.pos.x, d.pos.z, d.scale, d.rotY);
        }

        // ---------- Тучки ----------
        for (auto& c : g_clouds) {
            float tt = g_time * c.speed + c.phase;
            Vec3 pos = c.base;
            pos = addVec3(pos, Vec3{ c.amp * std::cos(tt), 0.5f * std::sin(tt * 1.7f), c.amp * std::sin(tt) });
            float T[16], S[16], M[16];
            makeTranslate(T, pos.x, pos.y, pos.z);
            makeScale(S, 1.0f, 1.0f, 1.0f);
            multiplyMat4(M, T, S);
            DrawMesh(cloudMesh, M);
        }

        // ---------- Шары ----------
        for (auto& b : g_balloons) {
            float T[16], S[16], M[16];
            makeTranslate(T, b.pos.x, b.pos.y, b.pos.z);
            makeScale(S, b.scale, b.scale, b.scale);
            multiplyMat4(M, T, S);
            DrawMesh(balloonMesh, M);
        }

        // ---------- Посылки ----------
        for (auto& p : g_packages) {
            if (!p.alive) continue;
            p.pos.y -= 8.0f * dt;
            if (p.pos.y <= 0.0f) { p.alive = false; continue; }
            float M[16];
            makeTranslate(M, p.pos.x, p.pos.y, p.pos.z);
            DrawMesh(packageMesh, M);
        }

        glBindVertexArray(0);
        glUseProgram(0);
        window.display();
    }

    // ---------- Release ----------
    glUseProgram(0);
    glDeleteProgram(Program);
    auto del = [](Mesh& m) {
        if (m.VAO) glDeleteVertexArrays(1, &m.VAO);
        if (m.VBO) glDeleteBuffers(1, &m.VBO);
        if (m.EBO) glDeleteBuffers(1, &m.EBO);
        if (m.texture) glDeleteTextures(1, &m.texture);
        };
    del(fieldMesh); del(treeMesh); del(airshipMesh); del(targetMesh);
    del(decorHouseMesh); del(decor1Mesh); del(decor2Mesh);
    del(cloudMesh); del(balloonMesh); del(packageMesh);

    return 0;
}