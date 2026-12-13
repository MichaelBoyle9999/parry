use parry3d::math::{Pose, Vector};
use parry3d::query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher};
use parry3d::shape::{Ball, TriMesh, TriMeshFlags, Triangle};

const RIDGE_HALF_LENGTH: f32 = 2.0;
const SLOPE_RUN: f32 = 2.0;
const SLOPE_DROP: f32 = 0.2;

fn ridge_end(z: f32) -> Vector {
    Vector::new(0.0, 0.0, z)
}

fn foot(x: f32, z: f32) -> Vector {
    Vector::new(x, -SLOPE_DROP, z)
}

/// One flank of a convex ridge along Z at x = 0, as its own mesh, wound upward, sloping down
/// towards `side` (-1 or 1) in X.
fn flank(side: f32) -> (Vec<Vector>, Vec<[u32; 3]>) {
    let x = side * SLOPE_RUN;
    let vertices = vec![
        ridge_end(-RIDGE_HALF_LENGTH),
        ridge_end(RIDGE_HALF_LENGTH),
        foot(x, RIDGE_HALF_LENGTH),
        foot(x, -RIDGE_HALF_LENGTH),
    ];
    let indices = if side < 0.0 {
        vec![[0, 2, 1], [0, 3, 2]]
    } else {
        vec![[0, 1, 2], [0, 2, 3]]
    };
    (vertices, indices)
}

fn flank_mesh(side: f32) -> TriMesh {
    let (vertices, indices) = flank(side);
    TriMesh::with_flags(vertices, indices, TriMeshFlags::FIX_INTERNAL_EDGES).unwrap()
}

fn flank_triangles(side: f32) -> Vec<Triangle> {
    let (vertices, indices) = flank(side);
    indices
        .iter()
        .map(|[a, b, c]| {
            Triangle::new(
                vertices[*a as usize],
                vertices[*b as usize],
                vertices[*c as usize],
            )
        })
        .collect()
}

fn normals_of_a_ball_on_the_ridge(mesh: &TriMesh) -> Vec<Vector> {
    let radius = 0.4;
    let ball_over_the_ridge = Pose::translation(0.0, radius - 1.0e-3, 0.0);
    let mut manifolds: Vec<ContactManifold<(), ()>> = Vec::new();
    DefaultQueryDispatcher
        .contact_manifolds(
            &ball_over_the_ridge,
            mesh,
            &Ball::new(radius),
            1.0e-3,
            &mut manifolds,
            &mut None,
        )
        .unwrap();
    manifolds
        .iter()
        .filter(|manifold| !manifold.points.is_empty())
        .map(|manifold| manifold.local_n1)
        .collect()
}

#[test]
fn a_ball_on_a_ridge_split_between_two_meshes_touches_neither_without_their_neighbors() {
    assert!(normals_of_a_ball_on_the_ridge(&flank_mesh(-1.0)).is_empty());
    assert!(normals_of_a_ball_on_the_ridge(&flank_mesh(1.0)).is_empty());
}

#[test]
fn a_ball_on_a_ridge_split_between_two_meshes_touches_each_straight_up_given_its_neighbors() {
    for side in [-1.0, 1.0] {
        let mut mesh = flank_mesh(side);
        mesh.add_border_neighbors(&flank_triangles(-side));

        let normals = normals_of_a_ball_on_the_ridge(&mesh);

        assert!(!normals.is_empty(), "flank {side} touches nothing");
        for normal in normals {
            assert!(
                (normal - Vector::Y).length() < 1.0e-5,
                "flank {side} touches along {normal:?}"
            );
        }
    }
}

#[test]
fn a_neighbor_meeting_none_of_the_mesh_s_vertices_leaves_its_pseudo_normals_as_they_are() {
    let mut mesh = flank_mesh(-1.0);
    let before = mesh.pseudo_normals().unwrap().clone();
    let elsewhere = Triangle::new(
        Vector::new(5.0, 0.0, 0.0),
        Vector::new(5.0, 0.0, 1.0),
        Vector::new(6.0, 0.0, 0.0),
    );

    mesh.add_border_neighbors(&[elsewhere]);

    let after = mesh.pseudo_normals().unwrap();
    assert_eq!(after.edges_pseudo_normal, before.edges_pseudo_normal);
    assert_eq!(after.vertices_pseudo_normal, before.vertices_pseudo_normal);
}

#[test]
fn a_neighbor_along_an_edge_the_mesh_s_own_triangles_share_leaves_that_edge_as_it_is() {
    let mut mesh = flank_mesh(-1.0);
    let before = mesh.pseudo_normals().unwrap().clone();
    let along_the_internal_edge = Triangle::new(
        ridge_end(-RIDGE_HALF_LENGTH),
        foot(-SLOPE_RUN, RIDGE_HALF_LENGTH),
        Vector::new(-1.0, 1.0, 0.0),
    );

    mesh.add_border_neighbors(&[along_the_internal_edge]);

    assert_eq!(
        mesh.pseudo_normals().unwrap().edges_pseudo_normal,
        before.edges_pseudo_normal
    );
}

const SURFACE_CELLS: u32 = 4;

fn surface_vertex(x: u32, z: u32) -> Vector {
    let (x, z) = (x as f32, z as f32);
    Vector::new(x, 0.3 * x * x - 0.2 * z + 0.1 * x * z, z)
}

/// The triangles of the cells from `first_x` up to `end_x` across a bumpy grid surface, wound
/// upward and split along each cell's diagonal.
fn surface_triangles(first_x: u32, end_x: u32) -> Vec<Triangle> {
    (0..SURFACE_CELLS)
        .flat_map(|z| (first_x..end_x).map(move |x| (x, z)))
        .flat_map(|(x, z)| {
            let corner = |dx, dz| surface_vertex(x + dx, z + dz);
            [
                Triangle::new(corner(0, 0), corner(0, 1), corner(1, 1)),
                Triangle::new(corner(0, 0), corner(1, 1), corner(1, 0)),
            ]
        })
        .collect()
}

fn mesh_of(triangles: &[Triangle]) -> TriMesh {
    let vertices = triangles
        .iter()
        .flat_map(|triangle| [triangle.a, triangle.b, triangle.c])
        .collect();
    let indices = (0..triangles.len() as u32)
        .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
        .collect();
    TriMesh::with_flags(vertices, indices, TriMeshFlags::FIX_INTERNAL_EDGES).unwrap()
}

fn vertex_pseudo_normal_at(mesh: &TriMesh, vertex: Vector) -> Vector {
    let id = mesh.vertices().iter().position(|v| *v == vertex).unwrap();
    mesh.pseudo_normals().unwrap().vertices_pseudo_normal[id].normalize()
}

#[test]
fn a_mesh_given_its_neighbors_takes_the_pseudo_normals_of_the_whole_surface() {
    let split = SURFACE_CELLS / 2;
    let (left, right) = (
        surface_triangles(0, split),
        surface_triangles(split, SURFACE_CELLS),
    );
    let whole = mesh_of(&[left.as_slice(), right.as_slice()].concat());
    let mut piece = mesh_of(&left);

    piece.add_border_neighbors(&right);

    let piece_edges = &piece.pseudo_normals().unwrap().edges_pseudo_normal;
    let whole_edges = &whole.pseudo_normals().unwrap().edges_pseudo_normal;
    for (i, (piece_edges, whole_edges)) in piece_edges.iter().zip(whole_edges).enumerate() {
        for (piece_edge, whole_edge) in piece_edges.iter().zip(whole_edges) {
            assert!(
                (piece_edge.normalize() - whole_edge.normalize()).length() < 1.0e-5,
                "triangle {i}: {piece_edge:?} vs {whole_edge:?}"
            );
        }
    }
    for vertex in left
        .iter()
        .flat_map(|triangle| [triangle.a, triangle.b, triangle.c])
    {
        let (in_piece, in_whole) = (
            vertex_pseudo_normal_at(&piece, vertex),
            vertex_pseudo_normal_at(&whole, vertex),
        );
        assert!(
            (in_piece - in_whole).length() < 1.0e-5,
            "vertex {vertex:?}: {in_piece:?} vs {in_whole:?}"
        );
    }
}
