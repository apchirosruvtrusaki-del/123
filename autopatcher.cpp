#define UNICODE
#include <windows.h>
#include <tlhelp32.h> // for memory operations
#include <cstdint>
#include <string>
#include <vector>
#include <iostream>

//
// used for xor-based string encryption
#include "x.hpp"

//
// simple macros for memory operations
#define write WriteProcessMemory
#define protect VirtualProtectEx

//
// get permissions to open process
static bool _priv() {
    HANDLE hToken{};
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &hToken)) return false;
    LUID luid{};
    if (!LookupPrivilegeValueW(nullptr, SE_DEBUG_NAME, &luid)) { CloseHandle(hToken); return false; }
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    tp.Privileges[0].Luid = luid;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    AdjustTokenPrivileges(hToken, FALSE, &tp, sizeof(tp), nullptr, nullptr);
    bool ok = (GetLastError() == ERROR_SUCCESS);
    CloseHandle(hToken);
    return ok;
}

//
// find running process (from snapshot)
static DWORD _find(const wchar_t* exe) {
    DWORD pid = 0;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return 0;
    PROCESSENTRY32W pe{ sizeof(pe) };
    if (Process32FirstW(snap, &pe)) {
        do {
            if (_wcsicmp(pe.szExeFile, exe) == 0) { pid = pe.th32ProcessID; break; }
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    return pid;
}

//
// get module base
static uintptr_t _base(DWORD pid, const wchar_t* moduleName) {
    uintptr_t base = 0;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid);
    if (snap == INVALID_HANDLE_VALUE) return 0;
    MODULEENTRY32W me{ sizeof(me) };
    if (Module32FirstW(snap, &me)) {
        do {
            if (_wcsicmp(me.szModule, moduleName) == 0) {
                base = reinterpret_cast<uintptr_t>(me.modBaseAddr);
                break;
            }
        } while (Module32NextW(snap, &me));
    }
    CloseHandle(snap);
    return base;
}

int wmain() {
    const wchar_t* TARGET_EXE = X(L"loader.exe"); // define the target program that we want to patch
    struct BytePatch { uint64_t rva; uint8_t value; };
    const BytePatch patches[] = {

    // list of patches
    // 0x address preset is required
    // remove the "->" address, only keep the byte you want to change to

    { 0x0000000000018AE9, 0xE9 },
    { 0x0000000000018AEA, 0xA6 },
    { 0x0000000000018AEB, 0x02 },
    { 0x0000000000018AEC, 0x00 }, };

    _priv();

    DWORD pid = _find(TARGET_EXE);
    if (!pid) {
        std::wcerr << X(L"start process first") << L"\n";
        Sleep(3000);
        return 1;
    }
    printf(X("process found. working on it...\n"));

    HANDLE hProc = OpenProcess(PROCESS_VM_OPERATION | PROCESS_VM_WRITE | PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, FALSE, pid);
    if (!hProc) {
        std::wcerr << X(L"failed. run as admin") << L"\n";
        Sleep(3000);
        return 2;
    }

    uintptr_t base = _base(pid, TARGET_EXE);
    if (!base) {
        std::wcerr << X(L"base lookup failed\n");
        CloseHandle(hProc);
        Sleep(3000);
        return 3;
    }

    //
    // start patching each address
    for (const auto& p : patches) {
        uintptr_t addr = base + static_cast<uintptr_t>(p.rva);
        DWORD oldProt = 0;
        if (!protect(hProc, reinterpret_cast<LPVOID>(addr), 1, PAGE_EXECUTE_READWRITE, &oldProt)) {
            std::wcerr << X(L"remote operation failed") << L"\n";
            continue;
        }

        SIZE_T wrote = 0;
        uint8_t val = p.value;
        BOOL ok = write(hProc, reinterpret_cast<LPVOID>(addr), &val, sizeof(val), &wrote);
        FlushInstructionCache(hProc, reinterpret_cast<LPCVOID>(addr), sizeof(val));

        DWORD tmp;
        protect(hProc, reinterpret_cast<LPVOID>(addr), 1, oldProt, &tmp);

        if (!ok || wrote != sizeof(val)) {
            std::wcerr << X(L"remote operation failed") << L"\n";
        }
    }

    printf(X("done. closing...\n"));

    CloseHandle(hProc);
    Sleep(3000);
    return 0;
}