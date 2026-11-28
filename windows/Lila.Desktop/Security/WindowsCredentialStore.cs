using System.Runtime.InteropServices;
using System.Text;
using Lila.Desktop.Core.Security;

namespace Lila.Desktop.Security;

public sealed class WindowsCredentialStore : ICredentialStore
{
    private const uint GenericCredential = 1;
    private const uint PersistLocalMachine = 2;
    private const string Target = "Lila.Desktop/127.0.0.1:8765";

    private readonly object _cacheLock = new();
    private bool _hasCachedToken;
    private string? _cachedToken;

    public string? ReadToken()
    {
        lock (_cacheLock)
        {
            if (_hasCachedToken)
                return _cachedToken;
        }

        if (!CredRead(Target, GenericCredential, 0, out var pointer))
        {
            var error = Marshal.GetLastWin32Error();
            if (error == 1168) // ERROR_NOT_FOUND
            {
                lock (_cacheLock)
                {
                    _cachedToken = null;
                    _hasCachedToken = true;
                }
                return null;
            }
            throw new InvalidOperationException($"Windows Credential Manager read failed ({error}).");
        }

        try
        {
            var credential = Marshal.PtrToStructure<NativeCredential>(pointer);
            string? value = null;
            if (credential.CredentialBlob != IntPtr.Zero && credential.CredentialBlobSize > 0)
            {
                var bytes = new byte[checked((int)credential.CredentialBlobSize)];
                Marshal.Copy(credential.CredentialBlob, bytes, 0, bytes.Length);
                value = Encoding.UTF8.GetString(bytes);
            }
            lock (_cacheLock)
            {
                _cachedToken = value;
                _hasCachedToken = true;
            }
            return value;
        }
        finally
        {
            CredFree(pointer);
        }
    }

    public void WriteToken(string token)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(token);
        var trimmed = token.Trim();
        var bytes = Encoding.UTF8.GetBytes(trimmed);
        if (bytes.Length > 5_120)
            throw new ArgumentOutOfRangeException(nameof(token), "Credential is too long.");

        var handle = GCHandle.Alloc(bytes, GCHandleType.Pinned);
        try
        {
            var credential = new NativeCredential
            {
                Type = GenericCredential,
                TargetName = Target,
                CredentialBlobSize = (uint)bytes.Length,
                CredentialBlob = handle.AddrOfPinnedObject(),
                Persist = PersistLocalMachine,
                UserName = Environment.UserName
            };
            if (!CredWrite(ref credential, 0))
                throw new InvalidOperationException(
                    $"Windows Credential Manager write failed ({Marshal.GetLastWin32Error()}).");
            lock (_cacheLock)
            {
                _cachedToken = trimmed;
                _hasCachedToken = true;
            }
        }
        finally
        {
            handle.Free();
            Array.Clear(bytes);
        }
    }

    public void DeleteToken()
    {
        if (!CredDelete(Target, GenericCredential, 0) && Marshal.GetLastWin32Error() != 1168)
            throw new InvalidOperationException(
                $"Windows Credential Manager delete failed ({Marshal.GetLastWin32Error()}).");
        lock (_cacheLock)
        {
            _cachedToken = null;
            _hasCachedToken = false;
        }
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct NativeCredential
    {
        public uint Flags;
        public uint Type;
        public string TargetName;
        public string? Comment;
        public System.Runtime.InteropServices.ComTypes.FILETIME LastWritten;
        public uint CredentialBlobSize;
        public IntPtr CredentialBlob;
        public uint Persist;
        public uint AttributeCount;
        public IntPtr Attributes;
        public string? TargetAlias;
        public string? UserName;
    }

    [DllImport("Advapi32.dll", EntryPoint = "CredReadW", CharSet = CharSet.Unicode,
        SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CredRead(string target, uint type, uint flags, out IntPtr credential);

    [DllImport("Advapi32.dll", EntryPoint = "CredWriteW", CharSet = CharSet.Unicode,
        SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CredWrite(ref NativeCredential credential, uint flags);

    [DllImport("Advapi32.dll", EntryPoint = "CredDeleteW", CharSet = CharSet.Unicode,
        SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool CredDelete(string target, uint type, uint flags);

    [DllImport("Advapi32.dll", EntryPoint = "CredFree", SetLastError = false)]
    private static extern void CredFree(IntPtr buffer);
}
