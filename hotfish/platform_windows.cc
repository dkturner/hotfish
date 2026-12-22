// Copyright (c) 2026 David Turner
// SPDX-License-Identifier: Apache-2.0
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <ole2.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <cstring>
#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#include "platform_file_drag.hpp"
#include <stdexcept>
#include <string>

namespace hotfish::platform {
namespace {
struct OleApartment {
    OleApartment() {
        if (FAILED(OleInitialize(nullptr)))
            throw std::runtime_error("file drags require an OLE single-threaded window thread");
    }
    ~OleApartment() { OleUninitialize(); }
};
struct ReleaseCOM {
    template<class T> void operator()(T* object) const { object->Release(); }
};
class WindowsFileDrag final : public FileDrag {
public:
    explicit WindowsFileDrag(HWND hwnd) : window(hwnd) {}
    bool begin(std::span<const std::filesystem::path> paths, double, double) override {
        const int physicalButton = GetSystemMetrics(SM_SWAPBUTTON) ? VK_RBUTTON : VK_LBUTTON;
        if (!(GetAsyncKeyState(physicalButton) & 0x8000)) return false;
        OleApartment apartment;
        IDataObject* data = nullptr;
        if (FAILED(SHCreateDataObject(nullptr, 0, nullptr, nullptr, IID_PPV_ARGS(&data))))
            throw std::runtime_error("could not create the file drag data object");
        std::unique_ptr<IDataObject, ReleaseCOM> payload(data);

        // CF_HDROP permits paths from different directories in one drag.
        std::wstring names;
        for (const auto& path : paths) {
            names.append(path.native());
            names.push_back(L'\0');
        }
        const auto bytes = (names.size() + 1) * sizeof(wchar_t);
        STGMEDIUM medium{};
        medium.tymed = TYMED_HGLOBAL;
        medium.hGlobal = GlobalAlloc(GHND, sizeof(DROPFILES) + bytes);
        if (!medium.hGlobal) throw std::bad_alloc();
        auto* files = static_cast<DROPFILES*>(GlobalLock(medium.hGlobal));
        if (!files) {
            ReleaseStgMedium(&medium);
            throw std::bad_alloc();
        }
        files->pFiles = sizeof(DROPFILES);
        files->fWide = TRUE;
        std::memcpy(files + 1, names.c_str(), bytes);
        GlobalUnlock(medium.hGlobal);
        FORMATETC format{CF_HDROP, nullptr, DVASPECT_CONTENT, -1, TYMED_HGLOBAL};
        if (FAILED(data->SetData(&format, &medium, TRUE))) {
            ReleaseStgMedium(&medium);
            throw std::runtime_error("could not publish the dragged paths");
        }
        if (GetCapture() == window) ReleaseCapture();
        DWORD effect = DROPEFFECT_NONE;
        const HRESULT result = SHDoDragDrop(window, data, nullptr, DROPEFFECT_COPY, &effect);
        return result == DRAGDROP_S_DROP || result == DRAGDROP_S_CANCEL;
    }
private:
    HWND window;
};
}
std::unique_ptr<FileDrag> createFileDrag(GLFWwindow* window) {
    return std::make_unique<WindowsFileDrag>(glfwGetWin32Window(window));
}
}
