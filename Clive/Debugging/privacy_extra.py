# Create separate QNode to capture state before privacy layer
@qml.qnode(dev)
def quantum_state_before_privacy(input_state):
    """Get quantum state immediately after amplitude encoding, before privacy layer."""
    qml.AmplitudeEmbedding(input_state, wires=range(n_qubits), normalize=True)
    return qml.state()

# Create separate QNode to capture state after privacy layer only (if privacy is used)
@qml.qnode(dev)
def quantum_state_after_privacy(input_state, fno_params):
    """Get quantum state after amplitude encoding and privacy layer (if enabled), before Fourier layers."""
    qml.AmplitudeEmbedding(input_state, wires=range(n_qubits), normalize=True)
    if USE_PRIVACY:
        privacy_params = fno_params[:privacy_params_count]
        quantum_differential_privacy_layer(privacy_params, epsilon=EPSILON)
    return qml.state()

# ===== QUANTUM DIFFERENTIAL PRIVACY VISUALIZATION =====
"""if USE_PRIVACY:
    print(f"\n🔒 Generating Quantum Differential Privacy Visualization...")

    # Create privacy comparison chart
    fig_privacy, axs_privacy = plt.subplots(2, 3, figsize=(18, 12))
    fig_privacy.suptitle(f'Quantum Differential Privacy Analysis (ε = {EPSILON})', fontsize=16, fontweight='bold')

    # Reshape privacy states for 2D visualization
    state_before_privacy = quantum_state_before_privacy(initial_norm)
    state_after_privacy = quantum_state_after_privacy(initial_norm, fno_params)
    amplitudes_before = qml.math.abs(state_before_privacy[:N])**2
    amplitudes_after = qml.math.abs(state_after_privacy[:N])**2
    
    amplitudes_before_2d = reshape_to_2d(np.array(amplitudes_before))
    amplitudes_after_2d = reshape_to_2d(np.array(amplitudes_after))
    privacy_difference_2d = amplitudes_after_2d - amplitudes_before_2d

    # Top row: Quantum state probability distributions
    im1_priv = axs_privacy[0, 0].imshow(amplitudes_before_2d, extent=extent, aspect='auto', cmap='Blues', origin='lower')
    axs_privacy[0, 0].set_title('Quantum State Before Privacy Layer\n|ψ⟩ = P|tumor_data⟩')
    axs_privacy[0, 0].set_xlabel('y Position')
    axs_privacy[0, 0].set_ylabel('x Position')
    plt.colorbar(im1_priv, ax=axs_privacy[0, 0], label='Probability Amplitude²')

    im2_priv = axs_privacy[0, 1].imshow(amplitudes_after_2d, extent=extent, aspect='auto', cmap='Reds', origin='lower')
    axs_privacy[0, 1].set_title('Quantum State After Privacy Layer\n|ψ′⟩ = QDP(|ψ⟩)')
    axs_privacy[0, 1].set_xlabel('y Position')
    axs_privacy[0, 1].set_ylabel('x Position')
    plt.colorbar(im2_priv, ax=axs_privacy[0, 1], label='Probability Amplitude²')

    # Privacy noise visualization
    im3_priv = axs_privacy[0, 2].imshow(np.abs(privacy_difference_2d), extent=extent, aspect='auto', cmap='plasma', origin='lower')
    axs_privacy[0, 2].set_title('Privacy Noise Magnitude\n|ψ′⟩ - |ψ⟩')
    axs_privacy[0, 2].set_xlabel('y Position')
    axs_privacy[0, 2].set_ylabel('x Position')
    plt.colorbar(im3_priv, ax=axs_privacy[0, 2], label='|Δ Probability|')

    # Bottom row: Privacy analysis
    # Amplitude comparison (1D view)
    axs_privacy[1, 0].plot(range(N), amplitudes_before, 'b-', linewidth=2, label='Before Privacy', alpha=0.7)
    axs_privacy[1, 0].plot(range(N), amplitudes_after, 'r-', linewidth=2, label='After Privacy', alpha=0.7)
    axs_privacy[1, 0].set_title('Quantum State Amplitude Comparison')
    axs_privacy[1, 0].set_xlabel('Quantum State Index')
    axs_privacy[1, 0].set_ylabel('Probability Amplitude²')
    axs_privacy[1, 0].legend()
    axs_privacy[1, 0].grid(True, alpha=0.3)

    # Privacy noise distribution
    privacy_noise = np.abs(amplitudes_after - amplitudes_before)
    axs_privacy[1, 1].hist(privacy_noise, bins=min(20, N//2), alpha=0.7, color='purple', edgecolor='black')
    axs_privacy[1, 1].set_title(f'Privacy Noise Distribution\n(Mean: {privacy_noise_magnitude:.5f})')
    axs_privacy[1, 1].set_xlabel('Privacy Noise Magnitude')
    axs_privacy[1, 1].set_ylabel('Frequency')
    axs_privacy[1, 1].grid(True, alpha=0.3)

    # Privacy metrics summary
    axs_privacy[1, 2].axis('off')
    axs_privacy[1, 2].text(0.1, 0.9, privacy_text, transform=axs_privacy[1, 2].transAxes, 
                           fontsize=10, verticalalignment='top', fontfamily='monospace',
                           bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))

    plt.tight_layout()
    plt.show()

    print(f"   ✅ Privacy visualization generated successfully!")
else:
    print(f"\n No Privacy Visualization (Standard Quantum Learning)")"""


