include("../important_functions.jl")
#We import the necessary functions from important_functions.jl, including visibility calculation and deterministic strategies.
na, nb, nx, ny = 2, 2, 2, 2
strategies = generate_strategies(na, nb, nx, ny)

function post_selected_props(η0, η1)
    """
    Theis function takes as an input the detection efficiencies η0 and η1 of the first and second outcome respectively of both Alice and Bob. 
    The function returns the post-selected probability distribution as described in Eq.23, where the orginal distribution, in this example
    is the CHSH distribution (p(a,b|x,y)=.25*(1 + (-1)^(a + b + x*y) / sqrt(2))).
    η0: Detection efficiency of the first outcome of both Alice and Bob.
    η1: Detection efficiency of the second outcome of both Alice and Bob.
    """
    na, nx, nb, ny = 2, 2, 2, 2
    p=Array{Float64}(undef, na, nb, nx, ny)
    N(x, y) = ((η0 + η1)^2 + (-1)^(x * y) * (η1 - η0)^2 / sqrt(2)) * 0.25
    @inbounds for a in 0:(na-1), b in 0:(nb-1), x in 0:(nx-1), y in 0:(ny-1)
        p[a+1, b+1, x+1, y+1] = 0.25 * (1 + (-1)^(a + b + x*y) / sqrt(2)) * (a == 0 ? η0 : η1) * (b == 0 ? η0 : η1) / N(x, y)
    end
    return p
end
function chsh_maximum(p)
    """
    The following function takes as input a probability distribution p of shape (na=2, nb=2, nx=2, ny=2) and calculates the maximum value of the CHSH expression
    for that distribution.
    """
    @inbounds begin
        e11 = p[1, 1, 1, 1] + p[2, 2, 1, 1] - p[1, 2, 1, 1] - p[2, 1, 1, 1]
        e21 = p[1, 1, 2, 1] + p[2, 2, 2, 1] - p[1, 2, 2, 1] - p[2, 1, 2, 1]
        e12 = p[1, 1, 1, 2] + p[2, 2, 1, 2] - p[1, 2, 1, 2] - p[2, 1, 1, 2]
        e22 = p[1, 1, 2, 2] + p[2, 2, 2, 2] - p[1, 2, 2, 2] - p[2, 1, 2, 2]
    end
    v1 = abs(-e11 + e21 + e12 + e22)
    v2 = abs(e11 - e21 + e12 + e22)
    v3 = abs(e11 + e21 - e12 - e22)
    v4 = abs(e11 + e21 + e12 - e22)
    return max(v1, v2, v3, v4)
end




function signaling_calc(p)
    """
    The function takes as an input a probablily distribution p and returns the apparent signalling α(ax,yy')=|p(a|x,y)-p(a|x,y')|
    and β(by,xx')=|p(b|x,y)-p(b|x',y)| as arrays of shape (na,nx,ny,ny) and (nb,ny,nx,nx) respectively.
    p: Probability distribution for which the signalling is to be calculated, it must have the shape array(na,nb,nx,ny).
    """
    na, nb, nx, ny = size(p)
    α=Array{Float64}(undef, na, nx, ny, ny)
    β=Array{Float64}(undef, nb, ny, nx, nx)
    @inbounds for a = 1:na, x = 1:nx, y = 1:ny, ys = 1:ny
        α[a, x, y, ys] = abs(sum(p[a, b, x, y] for b = 1:nb) - sum(p[a, b, x, ys] for b = 1:nb))
    end
    @inbounds for b = 1:nb, y = 1:ny, x = 1:nx, xs = 1:nx
        β[b, y, x, xs] = abs(sum(p[a, b, x, y] for a = 1:na) - sum(p[a, b, xs, y] for a = 1:na))
    end
    return α, β
end

η = range(0.1, 1, length=100)
# Above, we create a range of detection efficiencies from 0.1 to 1.


chsh_η = [chsh_maximum(post_selected_props(η1, η2)) for η1 in η, η2 in η]
# Above, we calculate the maximum CHSH value for the post-selected probability distribution for each pair of detection efficiencies (η1, η2) in the range.


chsh_v = [
    let props = post_selected_props(η1, η2), (sA, sB) = signaling_calc(props)
        calculate_visibility(props, sA, sB, strategies)
    end
    for η1 in η, η2 in η
]

"""
Above, we calculate the SLHV model visibility, defined in A1, of the post-selected CHSH probability distribution for each pair of detection efficiencies (η1, η2) in the range.
The signalling weights substituted into the visibility calculation are the apparent signalling weights of the post-selected probability distribution.
"""

using PyCall, LaTeXStrings




function η_chsh_surface_python(η0, η1, W_CHSH, visibility, Quantum_bound)
    """
    The following function takes as an input the detection efficiencies η0 and η1 and the correponding maximal CHSH value W_CHSH and the 
    corresponding visbility of the post-selected probability distribution. The output of the function is 3D surface plot of the maximal 
    CHSH value as a function of the detection efficiencies η0 and η1, with the color of the surface representing the visibility of the 
    post-selected probability distribution. 
    We choose the maximal visibilily of one to be represent by the color black, to indicate belonging to the SLHV model. 
    η0: Detection efficiency of the first outcome of both Alice and Bob, it must have the shape of a 1D array.
    η1: Detection efficiency of the second outcome of both Alice and Bob, it must have the shape of a 1D array.
    W_CHSH: Maximal CHSH value of the post-selected probability distribution, it must have the shape of a 2D array of size (length(η0), length(η1)).
    visibility: Visibility of the post-selected probability distribution, it must have the shape of a 2D array of size (length(η0), length(η1)).
    Quantum_bound: Theoretical bound for the CHSH value in the quantum case, it must have the shape of a 2D array of size (length(η0), length(η1)).
    """
    np = pyimport("numpy")
    mpl = pyimport("matplotlib")
    mpl.use("qtagg")
    plt = pyimport("matplotlib.pyplot")
    font_size = 13
    plt.rc("xtick", labelsize=font_size, direction="in", top=true)
    plt.rc("ytick", labelsize=font_size, direction="in", right=true)
    plt.rc("axes", labelsize=font_size)
    plt.rc("text", usetex=true)
    fig = plt.figure(figsize=(10 / 2.54, 8 / 2.54))
    ax = fig.add_subplot(111, projection="3d")
    η0, η1 = np.meshgrid(collect(η0), collect(η1))
    W_CHSH = np.array(W_CHSH)
    colors = mpl.cm.turbo(np.linspace(0, 1, 256))
    colors[end, :] = [0.0, 0.0, 0.0, 1.0]
    cmap = mpl.colors.ListedColormap(colors)
    norm = mpl.colors.Normalize(
        vmin=minimum(visibility),
        vmax=maximum(visibility)
    )
    facecolors = cmap(norm(visibility))
    ax.plot_surface(
        η0, η1, np.array(Quantum_bound),
        color="#442220",
        alpha=0.4,
        zorder=0
    )

    ax.plot_surface(
        η0, η1, W_CHSH,
        facecolors=facecolors,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=true,
        zorder=1
    )

    mappable = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cbar = fig.colorbar(
        mappable,
        ax=ax,
        label=L"$v$",
        extend="both"
    )
    ax.set_xlabel(L"$\eta_1$")
    ax.set_ylabel(L"$\eta_0$")
    ax.set_zlabel(L"$\mathcal{W}_{\scriptstyle \mathrm{CHSH}}$")
    plt.tight_layout()
    plt.show()
end




η_chsh_surface_python(η, η, chsh_η, chsh_v, [2*sqrt(2) for η1 in η, η2 in η])