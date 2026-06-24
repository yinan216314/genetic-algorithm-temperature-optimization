function volume_to_point_optimization()
    % Initialization
    close all; clear; clc;
    
    % Parameter settings
    Lx = 1.0; Ly = Lx;
    nx = 51; ny = 51;
    k0 = 1.0;       % Thermal conductivity of base material
    k1 = 500.0;     % Thermal conductivity of high-conductivity material
    T0 = 300.0;     % Boundary temperature
    q_source = 100; % Heat source intensity
    n_high = 390;   % Fixed number of high-conductivity material cells
    total_cells = nx * ny;

    % Genetic algorithm parameters
    pop_size = 50;
    max_generations = 100000;
    mutation_rate = 0.01;
    elite_ratio = 0.15;

    % Read initial k distribution（脚本假定在仓库根目录下运行）
    init_k = readmatrix('data/k_init.xlsx');
    
    % Verify initial high-conductivity material count
    init_high_count = sum(init_k(:) == k1);
    if init_high_count ~= n_high
        error('Initial high-conductivity material count in k.xlsx (%d) does not equal required 390', init_high_count);
    end
    
    % Initialize population
    population = initialize_population(pop_size, init_k, n_high, k1, k0);
    
    % Store best individual
    best_fitness = inf;
    best_individual = init_k;
    fitness_history = zeros(max_generations, 1);
    
    % Main loop
    for gen = 1:max_generations
        fitness = evaluate_population(population, Lx, q_source, T0, k0, k1);
        [min_fit, idx] = min(fitness);
        fitness_history(gen) = min_fit;
        
        if min_fit < best_fitness
            best_fitness = min_fit;
            best_individual = population(:,:,idx);
            fprintf('Generation %d: Best fitness = %.6f\n', gen, best_fitness);
        end

        % Save intermediate results every 1000 generations
        if mod(gen, 1000) == 0
            filename_k = sprintf('results/metrics/best_k_matrix_gen%d.xlsx', gen);
            filename_fit = sprintf('results/metrics/fitness_log_gen%d.xlsx', gen);
            writematrix(best_individual, filename_k);
            partial_log = array2table(fitness_history(1:gen), ...
                'VariableNames', {'BestFitness'});
            writetable(partial_log, filename_fit);
            fprintf('Generation %d: Intermediate results saved as %s and %s\n', gen, filename_k, filename_fit);
        end

        % Evolutionary operations
        selected = tournament_selection(population, fitness, pop_size);
        offspring = crossover(selected, pop_size, n_high, k1, k0);
        mutated = mutate(offspring, mutation_rate, n_high, k1, k0);
        elite_count = round(pop_size * elite_ratio);
        [~, elite_idx] = mink(fitness, elite_count);
        mutated(:,:,1:elite_count) = population(:,:,elite_idx);
        population = mutated;
    end
    
    % Save final results
    writematrix(best_individual, 'results/metrics/optimized_k.xlsx');
    final_high_count = sum(best_individual(:) == k1);
    fprintf('Optimization complete! Best fitness: %.6f\n', best_fitness);
    fprintf('Number of high-conductivity material cells: %d (required: 390)\n', final_high_count);

    % Visualization
    visualize_results(best_individual, Lx, q_source, T0, k0, fitness_history);
    
    % Save complete log and matrix
    T_log = array2table(fitness_history, ...
        'VariableNames', {'BestFitness'});
    writetable(T_log, 'results/metrics/fitness_log.xlsx');
    writematrix(best_individual, 'results/metrics/best_k_matrix.xlsx');
    fprintf('Excel files saved: fitness_log.xlsx and best_k_matrix.xlsx\n');

    % Save MAT file
    save('results/metrics/optimization_summary.mat', ...
        'best_individual', ...
        'best_fitness', ...
        'fitness_history', ...
        'final_high_count');
    fprintf('All optimization data saved to optimization_summary.mat\n');
end

%% Population initialization function - Ensure 390 high-conductivity material cells
function population = initialize_population(pop_size, init_k, n_high, k1, k0)
    [nx, ny] = size(init_k);
    population = repmat(init_k, 1, 1, pop_size);
    
    % Create initial connected region
    base_mask = (init_k == k1);
    
    for i = 1:pop_size
        new_mask = base_mask;
        
        % Randomly move high-conductivity material positions (keep count constant)
        for j = 1:round(n_high*0.1) % Move 10% of points
            % Randomly select a high-conductivity cell
            high_indices = find(new_mask);
            remove_idx = high_indices(randi(length(high_indices)));
            
            % Randomly select a low-conductivity cell
            low_indices = find(~new_mask);
            add_idx = low_indices(randi(length(low_indices)));
            
            % Move material
            new_mask(remove_idx) = false;
            new_mask(add_idx) = true;
        end
        
        % Enforce connectivity
        new_mask = enforce_connectivity(new_mask);
        
        % Verify count
        if nnz(new_mask) ~= n_high
            % Count correction
            current_count = nnz(new_mask);
            if current_count > n_high
                remove_count = current_count - n_high;
                indices = find(new_mask);
                remove_idx = indices(randperm(length(indices), remove_count));
                new_mask(remove_idx) = false;
            else
                add_count = n_high - current_count;
                indices = find(~new_mask);
                add_idx = indices(randperm(length(indices), add_count));
                new_mask(add_idx) = true;
            end
            new_mask = enforce_connectivity(new_mask);
        end
        
        % Update population
        population(:,:,i) = k1 * new_mask + k0 * (~new_mask);
    end
end

%% Enforce connectivity
function mask = enforce_connectivity(mask)
    [rows, cols] = size(mask);
    visited = false(rows, cols);
    labels = zeros(rows, cols);
    label = 0;

    % Directions for 8-connectivity
    dirs = [-1, -1; -1, 0; -1, 1;
             0, -1;         0, 1;
             1, -1;  1, 0;  1, 1];

    for i = 1:rows
        for j = 1:cols
            if mask(i,j) && ~visited(i,j)
                label = label + 1;
                queue = [i, j];
                visited(i,j) = true;
                labels(i,j) = label;

                while ~isempty(queue)
                    [x, y] = deal(queue(1,1), queue(1,2));
                    queue(1,:) = [];

                    for d = 1:size(dirs,1)
                        nx = x + dirs(d,1);
                        ny = y + dirs(d,2);
                        if nx >= 1 && nx <= rows && ny >= 1 && ny <= cols
                            if mask(nx,ny) && ~visited(nx,ny)
                                visited(nx,ny) = true;
                                labels(nx,ny) = label;
                                queue(end+1,:) = [nx, ny]; %#ok<AGROW>
                            end
                        end
                    end
                end
            end
        end
    end

    % Keep the largest connected region
    if label > 1
        counts = histcounts(labels(mask), 0.5:1:(label+0.5));
        [~, max_label] = max(counts);
        new_mask = (labels == max_label);

        % Recover lost cell count
        lost_count = sum(mask(:)) - sum(new_mask(:));
        if lost_count > 0
            boundary = find_boundary(new_mask);
            if numel(boundary) >= lost_count
                add_idx = boundary(randperm(numel(boundary), lost_count));
                new_mask(add_idx) = true;
            end
        end

        mask = new_mask;
    end
end


%% Population evaluation function
function fitness = evaluate_population(population, Lx, q_source, T0, k0, k1)
    pop_size = size(population, 3);
    fitness = zeros(pop_size, 1);
    
    parfor i = 1:pop_size
        k_matrix = population(:,:,i);
        
        % Check high-conductivity material count
        high_count = sum(k_matrix(:) == k1);
        if high_count ~= 390
            % Penalty for count error
            fitness(i) = 1e3 + abs(high_count - 390)*10;
            continue;
        end
        
        % Check connectivity
        mask = (k_matrix == k1);
        num_labels = count_connected_regions(mask);

        if num_labels > 1
        fitness(i) = 500 + num_labels*10;
        else
            % Calculate temperature field
            tolerance = 1e-5;
            [~, ~, T] = calculate_temperature_matrix(Lx, 0.1*Lx, q_source, T0, ...
                size(k_matrix,1), size(k_matrix,2), k_matrix, tolerance);
            
            % Calculate dimensionless average temperature
            T_reshaped = reshape(T, size(k_matrix))';
            T_dimensionless = k0 * (T_reshaped - T0) / (Lx^2 * q_source);
            fitness(i) = mean(T_dimensionless(:));
        end
    end
end

%% Tournament selection
function selected = tournament_selection(population, fitness, pop_size)
    [nx, ny] = size(population, [1,2]);
    selected = zeros(nx, ny, pop_size);
    tournament_size = 3;
    
    for i = 1:pop_size
        % Randomly select contestants
        contestants = randperm(size(population, 3), tournament_size);
        [~, best_idx] = min(fitness(contestants));
        selected(:,:,i) = population(:,:,contestants(best_idx));
    end
end

%% Crossover operation - Maintain 390 cells
function offspring = crossover(parents, pop_size, n_high, k1, k0)
    [nx, ny, ~] = size(parents);
    offspring = parents;
    
    for i = 1:2:pop_size-1
        parent1 = parents(:,:,i);
        parent2 = parents(:,:,i+1);
        
        % Create children
        child1 = parent1;
        child2 = parent2;
        
        % Randomly select crossover regions
        row_cross = randi([1, nx]);
        col_cross = randi([1, ny]);
        
        % Region 1 crossover
        region1 = parent1(1:row_cross, 1:col_cross);
        child1(1:row_cross, 1:col_cross) = parent2(1:row_cross, 1:col_cross);
        child2(1:row_cross, 1:col_cross) = region1;
        
        % Region 2 crossover
        region2 = parent1(row_cross+1:end, col_cross+1:end);
        child1(row_cross+1:end, col_cross+1:end) = parent2(row_cross+1:end, col_cross+1:end);
        child2(row_cross+1:end, col_cross+1:end) = region2;
        
        % Fix material counts
        child1 = fix_material_count(child1, n_high, k1, k0);
        child2 = fix_material_count(child2, n_high, k1, k0);
        
        % Update offspring
        offspring(:,:,i) = child1;
        offspring(:,:,i+1) = child2;
    end
end

%% Fix material count
function k_matrix = fix_material_count(k_matrix, n_high, k1, k0)
    mask = (k_matrix == k1);
    current_count = nnz(mask);
    
    if current_count > n_high
        % Remove excess points
        indices = find(mask);
        remove_idx = indices(randperm(length(indices), current_count - n_high));
        mask(remove_idx) = false;
    elseif current_count < n_high
        % Add missing points
        indices = find(~mask);
        add_idx = indices(randperm(length(indices), n_high - current_count));
        mask(add_idx) = true;
    end
    
    % Apply fixed mask
    k_matrix = k1 * mask + k0 * (~mask);
end

%% Mutation operation - Maintain 390 cells
function mutated = mutate(offspring, mutation_rate, n_high, k1, k0)
    [nx, ny, pop_size] = size(offspring);
    mutated = offspring;
    
    for i = 1:pop_size
        k_matrix = offspring(:,:,i);
        mask = (k_matrix == k1);
        
        % Select mutation points randomly
        mutation_points = rand(nx, ny) < mutation_rate;
        
        % Apply mutation: Swap high/low conductivity materials
        swap_mask = mutation_points & (mask | ~mask);
        
        % Calculate swap count
        swap_count = nnz(swap_mask);
        if swap_count > 0
            % Find positions to swap
            high_to_low = find(swap_mask & mask);
            low_to_high = find(swap_mask & ~mask);
            
            % Balance swap pairs
            swap_pairs = min(length(high_to_low), length(low_to_high));
            
            if swap_pairs > 0
                % Randomly select swap pairs
                idx1 = randperm(length(high_to_low), swap_pairs);
                idx2 = randperm(length(low_to_high), swap_pairs);
                
                % Perform swaps
                mask(high_to_low(idx1)) = false;
                mask(low_to_high(idx2)) = true;
            end
        end
        
        % Ensure correct count
        current_count = nnz(mask);
        if current_count ~= n_high
            % Count correction
            if current_count > n_high
                remove_count = current_count - n_high;
                indices = find(mask);
                remove_idx = indices(randperm(length(indices), remove_count));
                mask(remove_idx) = false;
            else
                add_count = n_high - current_count;
                indices = find(~mask);
                add_idx = indices(randperm(length(indices), add_count));
                mask(add_idx) = true;
            end
        end
        
        % Enforce connectivity
        mask = enforce_connectivity(mask);
        
        % Update individual
        mutated(:,:,i) = k1 * mask + k0 * (~mask);
    end
end

%% Visualize results
function visualize_results(k_matrix, Lx, q_source, T0, k0, fitness_history)
    % Calculate temperature field
    tolerance = 1e-5;
    [~, ~, T] = calculate_temperature_matrix(Lx, 0.1*Lx, q_source, T0, ...
        size(k_matrix,1), size(k_matrix,2), k_matrix, tolerance);
    
    % Calculate dimensionless temperature
    T_reshaped = reshape(T, size(k_matrix))';
    T_dimensionless = k0 * (T_reshaped - T0) / (Lx^2 * q_source);
    avg_temp = mean(T_dimensionless(:));
    high_count = sum(k_matrix(:) == max(k_matrix(:)));
    
    % Create three-plot layout
    figure('Position', [100, 100, 1400, 500]);
    
    % Thermal conductivity distribution
    subplot(1,3,1);
    imagesc(k_matrix);
    colormap(jet);
    colorbar;
    title(sprintf('Thermal Conductivity Distribution\nHigh-conductivity cells: %d', high_count));
    xlabel('x'); ylabel('y');
    axis equal tight;
    
    % Temperature field
    subplot(1,3,2);
    contourf(T_dimensionless, 50, 'LineStyle', 'none');
    colormap(jet);
    colorbar;
    title(sprintf('Temperature Field\nAvg. dimensionless temperature: %.4f', avg_temp));
    xlabel('x'); ylabel('y');
    axis equal tight;
    
    % Fitness evolution curve
    subplot(1,3,3);
    plot(fitness_history, 'LineWidth', 2);
    title('Fitness Evolution Curve');
    xlabel('Generation');
    ylabel('Average Dimensionless Temperature');
    grid on;
    
    % Save results
    saveas(gcf, 'results/figures/optimized_results.png');
    fprintf('Optimization results saved as results/figures/optimized_results.png\n');
end

%% Temperature calculation function (same as vp_simulator.m)
function [A, b, T] = calculate_temperature_matrix(L, a, q, T0, mesh_x, mesh_y, given_distribution, epsilon)
    A = sparse(mesh_x*mesh_y, mesh_x*mesh_y);
    b = zeros(mesh_x*mesh_y, 1);
    T = ones(mesh_x*mesh_y, 1) * T0;

    delta_x = L / mesh_x;
    delta_y = L / mesh_y;
    delta_x_square = delta_x^2;
    delta_y_square = delta_y^2;

    start_index = int32((L - a) / 2 / delta_x) + 1;
    end_index = int32((L + a) / 2 / delta_x) + 1;

    converged = false;
    k_averages = compute_directional_averages(given_distribution);

    for i = 1:mesh_x
        for j = 1:mesh_y
            idx = indexer(i, j, mesh_x);

            if i == 1
                A(idx, indexer(i+1, j, mesh_x)) = 1;
            end
            if i == mesh_x
                A(idx, indexer(i-1, j, mesh_x)) = 1;
            end
            if i > 1 && i < mesh_x && j == 1
                A(idx, indexer(i, j+1, mesh_x)) = 1;
            end
            if i > 1 && i < mesh_x && j == mesh_y
                A(idx, indexer(i, j-1, mesh_x)) = 1;
            end
            if i > 1 && i < mesh_x && j > 1 && j < mesh_y
                S = (k_averages(i, j, 2) + k_averages(i, j, 1)) / delta_x_square + (k_averages(i, j, 3) + k_averages(i, j, 4)) / delta_y_square;
                A(idx, indexer(i-1, j, mesh_x)) = k_averages(i, j, 1) / S / delta_x_square;
                A(idx, indexer(i+1, j, mesh_x)) = k_averages(i, j, 2) / S / delta_x_square;
                A(idx, indexer(i, j-1, mesh_x)) = k_averages(i, j, 3) / S / delta_y_square;
                A(idx, indexer(i, j+1, mesh_x)) = k_averages(i, j, 4) / S / delta_y_square;
                b(idx) = q / S;
            end
        end
    end

    while ~converged
        T_old = T;
        T = A * T_old + b;
        for i = start_index:end_index
            T(indexer(mesh_x, i, mesh_x)) = T0;
        end
        max_abs_error = mean(abs(T - T_old));
        if max_abs_error < epsilon
            converged = true;
        end
    end
end

%% Helper function (same as vp_simulator.m)
function index = indexer(i, j, mesh_x)
    index = (i-1)*mesh_x + j;
end

function averages = compute_directional_averages(matrix)
    [rows, cols] = size(matrix);
    averages = zeros(rows, cols, 4);

    for i = 1:rows
        for j = 1:cols
            if i == 1
                averages(i, j, 1) = matrix(i, j) / 2;
            else
                averages(i, j, 1) = (matrix(i, j) + matrix(i-1, j)) / 2;
            end
            
            
            if i == rows
                averages(i, j, 2) = matrix(i, j) / 2;
            else
                averages(i, j, 2) = (matrix(i, j) + matrix(i+1, j)) / 2;
            end
            
            if j == 1
                averages(i, j, 3) = matrix(i, j) / 2;
            else
                averages(i, j, 3) = (matrix(i, j) + matrix(i, j-1)) / 2;
            end
            
            if j == cols
                averages(i, j, 4) = matrix(i, j) / 2;
            else
                averages(i, j, 4) = (matrix(i, j) + matrix(i, j+1)) / 2;
            end
        end
    end
end

function boundary = find_boundary(mask)
    [rows, cols] = size(mask);
    boundary = [];

    % 4-connectivity directions
    dirs = [-1,0; 1,0; 0,-1; 0,1];

    for i = 1:rows
        for j = 1:cols
            if mask(i,j)
                for d = 1:size(dirs,1)
                    ni = i + dirs(d,1);
                    nj = j + dirs(d,2);
                    if ni >= 1 && ni <= rows && nj >= 1 && nj <= cols
                        if ~mask(ni,nj)
                            boundary(end+1) = sub2ind([rows, cols], ni, nj); %#ok<AGROW>
                        end
                    end
                end
            end
        end
    end

    boundary = unique(boundary);
end

function num_labels = count_connected_regions(mask)
    [rows, cols] = size(mask);
    visited = false(rows, cols);
    num_labels = 0;

    dirs = [-1, -1; -1, 0; -1, 1;
             0, -1;         0, 1;
             1, -1;  1, 0;  1, 1];

    for i = 1:rows
        for j = 1:cols
            if mask(i,j) && ~visited(i,j)
                num_labels = num_labels + 1;
                queue = [i, j];
                visited(i,j) = true;

                while ~isempty(queue)
                    [x, y] = deal(queue(1,1), queue(1,2));
                    queue(1,:) = [];

                    for d = 1:size(dirs,1)
                        nx = x + dirs(d,1);
                        ny = y + dirs(d,2);
                        if nx >= 1 && nx <= rows && ny >= 1 && ny <= cols
                            if mask(nx,ny) && ~visited(nx,ny)
                                visited(nx,ny) = true;
                                queue(end+1,:) = [nx, ny]; %#ok<AGROW>
                            end
                        end
                    end
                end
            end
        end
    end
end

