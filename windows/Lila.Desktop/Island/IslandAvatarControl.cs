using System.ComponentModel;
using System.Drawing.Drawing2D;

namespace Lila.Desktop.Island;

public enum IslandVisualState
{
    Idle,
    Listening,
    Speaking,
    Attention,
    Thinking,
    Interrupted,
    Muted,
    Error,
    Disconnected
}

public sealed class IslandAvatarControl : Control
{
    private readonly System.Windows.Forms.Timer _pulse = new() { Interval = 32 };
    private IslandVisualState _state;
    private bool _isMuted;
    private float _phase;
    private long _flashStartedTimestamp;
    private bool _flashingMute;

    [Browsable(false)]
    [DesignerSerializationVisibility(DesignerSerializationVisibility.Hidden)]
    public IslandVisualState State
    {
        get => _state;
        set
        {
            if (_state == value)
                return;
            _state = value;
            UpdateTimerState();
            Invalidate();
        }
    }

    [Browsable(false)]
    [DesignerSerializationVisibility(DesignerSerializationVisibility.Hidden)]
    public bool IsMuted
    {
        get => _isMuted;
        set
        {
            if (_isMuted == value)
                return;
            _isMuted = value;
            Invalidate();
        }
    }

    public IslandAvatarControl()
    {
        SetStyle(
            ControlStyles.UserPaint |
            ControlStyles.AllPaintingInWmPaint |
            ControlStyles.OptimizedDoubleBuffer |
            ControlStyles.ResizeRedraw |
            ControlStyles.Opaque,
            true);
        BackColor = Color.FromArgb(20, 24, 32);
        AccessibleName = "Lila activity";
        Size = new Size(40, 40);
        _pulse.Tick += (_, _) =>
        {
            _phase = (_phase + 0.028f) % 1f;
            if (_flashingMute &&
                System.Diagnostics.Stopwatch.GetElapsedTime(_flashStartedTimestamp).TotalMilliseconds >= 360)
            {
                _flashingMute = false;
                UpdateTimerState();
            }
            Invalidate();
        };
    }

    protected override void OnPaintBackground(PaintEventArgs pevent)
    {
        // Cleared explicitly in OnPaint
    }

    protected override void OnSizeChanged(EventArgs e)
    {
        base.OnSizeChanged(e);
        if (Width < 4 || Height < 4)
            return;
        using var path = new GraphicsPath();
        path.AddEllipse(0, 0, Width, Height);
        var prev = Region;
        Region = new Region(path);
        prev?.Dispose();
    }

    public void FlashMuteBadge()
    {
        _flashingMute = true;
        _flashStartedTimestamp = System.Diagnostics.Stopwatch.GetTimestamp();
        UpdateTimerState();
        Invalidate();
    }

    private void UpdateTimerState()
    {
        var needsAnimation = _flashingMute ||
            _state is IslandVisualState.Listening or IslandVisualState.Speaking or
                IslandVisualState.Attention or IslandVisualState.Thinking;
        if (needsAnimation)
            _pulse.Start();
        else
            _pulse.Stop();
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        var graphics = e.Graphics;
        var surfaceBg = Parent?.BackColor is { A: 255 } pBg ? pBg : Color.FromArgb(20, 24, 32);
        graphics.Clear(surfaceBg);
        graphics.SmoothingMode = SmoothingMode.AntiAlias;
        graphics.PixelOffsetMode = PixelOffsetMode.HighQuality;
        var size = Math.Min(ClientSize.Width, ClientSize.Height);
        var scale = size / 48f;
        if (scale <= 0)
            return;

        var origin = new PointF((ClientSize.Width - 48 * scale) / 2f,
            (ClientSize.Height - 48 * scale) / 2f);
        var center = new PointF(origin.X + 24f * scale, origin.Y + 24f * scale);
        var coreR = 13.0f * scale;
        var accent = AccentColor();
        var t = _phase * MathF.Tau;
        var amp = StateAmplitude();
        var lvl = 0.55f + 0.45f * MathF.Sin(t * 2f) * MathF.Sin(t + 1f);

        // 1. Soft outer ambient glow
        using (var haloPath = new GraphicsPath())
        {
            var haloR = 23.2f * scale;
            haloPath.AddEllipse(center.X - haloR, center.Y - haloR, haloR * 2f, haloR * 2f);
            using var haloBrush = new PathGradientBrush(haloPath)
            {
                CenterPoint = center,
                CenterColor = Color.FromArgb((int)(95 + 65 * amp), accent),
                SurroundColors = [Color.FromArgb(0, accent)]
            };
            graphics.FillEllipse(haloBrush, center.X - haloR, center.Y - haloR, haloR * 2f, haloR * 2f);
        }

        // 2. Clipped obsidian inner sphere + 4 orbiting luminous plasma blobs
        var saved = graphics.Save();
        using (var sphereClip = new GraphicsPath())
        {
            sphereClip.AddEllipse(center.X - coreR, center.Y - coreR, coreR * 2f, coreR * 2f);
            graphics.SetClip(sphereClip);
        }
        using (var coreFill = new SolidBrush(Color.FromArgb(240, 6, 8, 18)))
            graphics.FillEllipse(coreFill, center.X - coreR, center.Y - coreR, coreR * 2f, coreR * 2f);

        for (var i = 0; i < 4; i++)
        {
            var angle = t * (0.8f + i * 0.25f) + i * 1.7f;
            var blobR = coreR * (0.62f + 0.14f * MathF.Sin(t * 1.4f + i));
            var orbitK = 0.40f * (1f + amp * lvl * 0.55f);
            var bx = center.X + MathF.Cos(angle) * coreR * orbitK;
            var by = center.Y + MathF.Sin(angle * 1.2f) * coreR * orbitK;
            var blobColor = (i % 2 == 1)
                ? Color.FromArgb(205, accent)
                : Color.FromArgb(165, 255, 255, 255);
            using var bp = new GraphicsPath();
            bp.AddEllipse(bx - blobR, by - blobR, blobR * 2f, blobR * 2f);
            using var bb = new PathGradientBrush(bp)
            {
                CenterPoint = new PointF(bx, by),
                CenterColor = blobColor,
                SurroundColors = [Color.FromArgb(0, accent)]
            };
            graphics.FillEllipse(bb, bx - blobR, by - blobR, blobR * 2f, blobR * 2f);
        }
        graphics.Restore(saved);

        // 3. Undulating organic wave ring around the core
        const int waveSteps = 64;
        var wavePts = new PointF[waveSteps];
        for (var i = 0; i < waveSteps; i++)
        {
            var a = (i / (float)waveSteps) * MathF.Tau;
            var w = MathF.Sin(a * 5f + t * 3f) * MathF.Sin(a * 3f - t * 2.2f)
                  + 0.4f * MathF.Sin(a * 9f + t * 5f);
            var dist = coreR * 1.24f + w * coreR * 0.22f * amp * (0.45f + lvl);
            wavePts[i] = new PointF(center.X + MathF.Cos(a) * dist, center.Y + MathF.Sin(a) * dist);
        }
        using (var wavePen = new Pen(Color.FromArgb(238, accent), Math.Max(1.6f, 1.8f * scale)))
            graphics.DrawClosedCurve(wavePen, wavePts, 0.35f, FillMode.Alternate);

        // 4. Thin outer orbital track + Thinking 14-dot comet trail
        var orbitR = coreR * 1.50f;
        using (var trackPen = new Pen(Color.FromArgb(75, accent), Math.Max(1f, 1.0f * scale)))
            graphics.DrawEllipse(trackPen, center.X - orbitR, center.Y - orbitR, orbitR * 2f, orbitR * 2f);

        if (_state == IslandVisualState.Thinking)
        {
            for (var i = 0; i < 14; i++)
            {
                var dotAngle = t * 2.4f - i * 0.22f;
                var dotAlpha = Math.Clamp((int)((1f - i * 0.068f) * 255), 10, 255);
                var dotR = Math.Max(0.9f * scale, (1.85f - i * 0.09f) * scale);
                var dx = center.X + MathF.Cos(dotAngle) * orbitR;
                var dy = center.Y + MathF.Sin(dotAngle) * orbitR;
                using var dotBrush = new SolidBrush(Color.FromArgb(dotAlpha, accent));
                graphics.FillEllipse(dotBrush, dx - dotR, dy - dotR, dotR * 2f, dotR * 2f);
            }
        }

        // Mute badge (.mbadge: 14x14 #FF5D5D circle at bottom-right with white minus bar & .flash scale(1.8))
        if (_isMuted || _state == IslandVisualState.Muted)
        {
            var flashFactor = 1f;
            if (_flashingMute)
            {
                var elapsedMs = (float)System.Diagnostics.Stopwatch.GetElapsedTime(_flashStartedTimestamp).TotalMilliseconds;
                var flashT = Math.Clamp(elapsedMs / 360f, 0f, 1f);
                flashFactor = 1f + 0.8f * MathF.Sin(flashT * MathF.PI);
            }
            var baseBadgeSize = 15.5f * scale;
            var badgeSize = baseBadgeSize * flashFactor;
            var badgeCenter = new PointF(origin.X + 39.5f * scale, origin.Y + 39.5f * scale);
            var badgeRect = new RectangleF(
                badgeCenter.X - badgeSize / 2f,
                badgeCenter.Y - badgeSize / 2f,
                badgeSize,
                badgeSize);

            if (_flashingMute)
            {
                using var flashGlow = new SolidBrush(Color.FromArgb(110, 255, 93, 93));
                graphics.FillEllipse(flashGlow, RectangleF.Inflate(badgeRect, 3.5f * scale, 3.5f * scale));
            }
            using (var badgeFill = new SolidBrush(Color.FromArgb(255, 93, 93)))
                graphics.FillEllipse(badgeFill, badgeRect);
            using (var badgeBorder = new Pen(Color.FromArgb(190, 18, 22, 30), 1.6f * scale))
                graphics.DrawEllipse(badgeBorder, badgeRect);

            var barHalfW = 3.2f * scale * flashFactor;
            using var barPen = new Pen(Color.White, Math.Max(1.6f, 1.8f * scale * flashFactor))
            {
                StartCap = LineCap.Round,
                EndCap = LineCap.Round
            };
            graphics.DrawLine(barPen, badgeCenter.X - barHalfW, badgeCenter.Y, badgeCenter.X + barHalfW, badgeCenter.Y);
        }
    }

    private float StateAmplitude() => _state switch
    {
        IslandVisualState.Listening => 0.60f,
        IslandVisualState.Thinking => 0.28f,
        IslandVisualState.Speaking => 0.75f,
        IslandVisualState.Attention or IslandVisualState.Interrupted => 0.55f,
        _ => 0.14f
    };

    private Color AccentColor() => _state switch
    {
        IslandVisualState.Listening => Color.FromArgb(70, 225, 255),
        IslandVisualState.Speaking => Color.FromArgb(255, 105, 200),
        IslandVisualState.Attention or IslandVisualState.Interrupted => Color.FromArgb(255, 184, 107),
        IslandVisualState.Thinking => Color.FromArgb(176, 108, 255),
        IslandVisualState.Muted or IslandVisualState.Error => Color.FromArgb(255, 100, 100),
        IslandVisualState.Disconnected => Color.FromArgb(125, 132, 145),
        _ => Color.FromArgb(124, 156, 255)
    };

    protected override void Dispose(bool disposing)
    {
        if (disposing)
            _pulse.Dispose();
        base.Dispose(disposing);
    }
}
