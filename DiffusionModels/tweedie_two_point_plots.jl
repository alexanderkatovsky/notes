# Generate figures for the worked two-point manifold example of Tweedie's formula
# in AdaptiveFilteringToDiffusionModels.md.

ENV["GKSwstype"] = "100"  # headless GR backend

using Plots
using LaTeXStrings
using Random

mkpath(joinpath(@__DIR__, "figures"))

# Stable log(cosh(z)) to avoid overflow for large |z|
logcosh(z) = abs(z) + log1p(exp(-2 * abs(z))) - log(2)

# 1D two-point manifold q(x) = 0.5 δ_{-1} + 0.5 δ_{+1}, y = x + σ ε
log_p_1d(y, σ) = -0.5 * log(2π * σ^2) - (y^2 + 1) / (2 * σ^2) + logcosh(y / σ^2)
score_1d(y, σ) = (tanh(y / σ^2) - y) / σ^2
tweedie_1d(y, σ) = tanh(y / σ^2)
jacobian_1d(y, σ) = sech(y / σ^2)^2 / σ^2

# 2D two-point manifold x ∈ {(-1, 0), (+1, 0)}, y = x + σ ε
log_p_2d(y1, y2, σ) = -log(2π * σ^2) - (y1^2 + y2^2 + 1) / (2 * σ^2) + logcosh(y1 / σ^2)

default(
    fontfamily = "Computer Modern",
    titlefontsize = 11,
    guidefontsize = 10,
    tickfontsize = 8,
    legendfontsize = 8,
    linewidth = 2.0,
    framestyle = :box,
    grid = true,
    gridalpha = 0.25,
    dpi = 220,
)

# ==============================================================================
# Figure 1: 1D curves across noise regimes (bimodal, critical σ=1, unimodal)
# ==============================================================================
ys = range(-2.5, 2.5, length = 600)
sigmas = [0.35, 0.7, 1.0, 1.6]
labels = [L"\sigma = 0.35\ \mathrm{(bimodal)}",
          L"\sigma = 0.70\ \mathrm{(bimodal)}",
          L"\sigma = 1.00\ \mathrm{(critical)}",
          L"\sigma = 1.60\ \mathrm{(unimodal)}"]
colors = [:royalblue3, :teal, :darkorange2, :crimson]

p1 = plot(title = L"\mathrm{(a)\ Noisy\ log\ density:}\ \log p(y)",
          xlabel = L"y", ylabel = L"\log p(y)", ylims = (-5.8, 0.1), legend = :bottom)
vline!(p1, [-1, 1], color = :gray, linestyle = :dash, linewidth = 1.0, label = false)

p2 = plot(title = L"\mathrm{(b)\ Score:}\ \nabla_y \log p(y)",
          xlabel = L"y", ylabel = L"\nabla_y \log p(y)", ylims = (-8.0, 8.0), legend = false)
hline!(p2, [0], color = :gray, linestyle = :dot, linewidth = 1.0, label = false)
vline!(p2, [-1, 1], color = :gray, linestyle = :dash, linewidth = 1.0, label = false)

p3 = plot(title = L"\mathrm{(c)\ First\ order\ Tweedie:}\ \mathbb{E}[x \mid y] = \tanh(y/\sigma^2)",
          xlabel = L"y", ylabel = L"\mathbb{E}[x \mid y]", ylims = (-1.18, 1.18), legend = false)
hline!(p3, [-1, 1], color = :gray, linestyle = :dash, linewidth = 1.0, label = false)
vline!(p3, [-1, 1], color = :gray, linestyle = :dash, linewidth = 1.0, label = false)

p4 = plot(title = L"\mathrm{(d)\ Second\ order\ Tweedie:}\ \nabla_y \mathbb{E}[x \mid y] = \frac{1}{\sigma^2}\mathrm{sech}^2(y/\sigma^2)",
          xlabel = L"y", ylabel = L"\nabla_y \mathbb{E}[x \mid y]", ylims = (-0.3, 8.8), legend = false)
vline!(p4, [-1, 1], color = :gray, linestyle = :dash, linewidth = 1.0, label = false)

for (σ, lbl, col) in zip(sigmas, labels, colors)
    plot!(p1, ys, log_p_1d.(ys, σ), label = lbl, color = col)
    plot!(p2, ys, score_1d.(ys, σ), color = col)
    plot!(p3, ys, tweedie_1d.(ys, σ), color = col)
    plot!(p4, ys, jacobian_1d.(ys, σ), color = col)
end

fig1 = plot(p1, p2, p3, p4, layout = (2, 2), size = (960, 680), margin = 5Plots.mm)
savefig(fig1, joinpath(@__DIR__, "figures", "tweedie_two_point_1d.png"))

# ==============================================================================
# Figure 2: 2D concentric contours of log p(y), noisy samples & Tweedie jumps
# ==============================================================================
rng = MersenneTwister(42)
y1_grid = range(-2.6, 2.6, length = 180)
y2_grid = range(-2.2, 2.2, length = 150)

function make_2d_panel(σ, title_str, zfloor, show_legend)
    Z = [log_p_2d(y1, y2, σ) for y2 in y2_grid, y1 in y1_grid]
    zmax = maximum(Z)
    Z_rel = clamp.(Z .- zmax, zfloor, 0.0)

    plt = contourf(
        y1_grid, y2_grid, Z_rel,
        levels = range(zfloor, 0.0, length = 17),
        clims = (zfloor, 0.0),
        color = :Blues,
        aspect_ratio = :equal,
        xlims = (-2.6, 2.6),
        ylims = (-2.2, 2.2),
        xlabel = L"y_1",
        ylabel = L"y_2",
        title = title_str,
        colorbar = true,
        colorbar_title = L"\log p(y) - \max \log p",
        legend = show_legend ? :bottomleft : false,
    )
    contour!(
        plt, y1_grid, y2_grid, Z_rel,
        levels = range(zfloor, 0.0, length = 17)[2:end-1],
        color = :navy,
        alpha = 0.35,
        linewidth = 0.7,
        colorbar = false,
        label = false,
    )

    # Sample noisy points y = x + σ ε
    n_pts = 260
    signs = rand(rng, (-1.0, 1.0), n_pts)
    sx = signs .+ σ .* randn(rng, n_pts)
    sy = σ .* randn(rng, n_pts)
    scatter!(
        plt, sx, sy,
        markersize = 2.0,
        markercolor = :white,
        markerstrokewidth = 0.4,
        markerstrokecolor = :gray20,
        alpha = 0.55,
        label = show_legend ? L"\mathrm{Noisy\ samples}\ y = x + \sigma\varepsilon" : false,
    )

    # Convex hull [-1, 1] x {0}
    plot!(plt, [-1.0, 1.0], [0.0, 0.0],
          color = :darkorange2, linestyle = :dash, linewidth = 2.2,
          label = show_legend ? L"\mathrm{conv}(\mathcal{M}) = [-1,1]\times\{0\}" : false)

    # Tweedie one-shot jump arrows: y -> E[x | y] = (tanh(y1 / σ^2), 0)
    # Note: E[x|y] - y = σ^2 ∇ log p(y)
    ax_pts = [
        (-2.0,  1.35), (-1.4,  1.45), (-0.7,  1.25), (-0.15,  1.10),
        ( 0.15, 1.10), ( 0.7,  1.25), ( 1.4,  1.45), ( 2.0,   1.35),
        (-2.0, -1.35), (-1.4, -1.45), (-0.7, -1.25), (-0.15, -1.10),
        ( 0.15,-1.10), ( 0.7, -1.25), ( 1.4, -1.45), ( 2.0,  -1.35),
    ]
    qx = Float64[p[1] for p in ax_pts]
    qy = Float64[p[2] for p in ax_pts]
    qu = Float64[tanh(p[1] / σ^2) - p[1] for p in ax_pts]
    qv = Float64[-p[2] for p in ax_pts]
    quiver!(plt, qx, qy, quiver = (qu, qv),
            color = :crimson, linewidth = 1.25, arrow = arrow(:closed, :head, 0.07, 0.05))

    # Mark endpoints of Tweedie jumps on the y1-axis
    scatter!(plt, qx .+ qu, qy .+ qv,
             markersize = 3.2, markercolor = :crimson, markerstrokewidth = 0.0,
             label = show_legend ? L"\mathrm{Tweedie\ jump}\ \mathbb{E}[x \mid y]" : false)

    # Manifold points (-1, 0) and (+1, 0)
    scatter!(plt, [-1.0, 1.0], [0.0, 0.0],
             markershape = :star5, markersize = 10,
             markercolor = :gold, markerstrokecolor = :black, markerstrokewidth = 1.0,
             label = show_legend ? L"\mathrm{Manifold}\ \mathcal{M} = \{(\pm 1, 0)\}" : false)

    return plt
end

q1 = make_2d_panel(0.45, L"\mathrm{Small\ noise}\ (\sigma = 0.45):\ \mathrm{concentric\ modes}", -8.0, true)
q2 = make_2d_panel(1.30, L"\mathrm{Large\ noise}\ (\sigma = 1.30):\ \mathrm{merged\ mode,\ off\ manifold\ blur}", -2.8, false)

fig2 = plot(q1, q2, layout = (1, 2), size = (1160, 470), margin = 5Plots.mm)
savefig(fig2, joinpath(@__DIR__, "figures", "tweedie_two_point_2d.png"))

println("Saved figures successfully.")
